# Paper Reference: Gatheral, Jaisson & Rosenbaum (2014), "Volatility is Rough"

> One paper per file. Registry, reading order, and the cross-paper concept index live in [`INDEX.md`](INDEX.md).
> **Consolidation note (2026-07-13):** formerly `rough_volatility_reference.md`; content unchanged.
> **Companions:** `../stochastic-volatility-models.md` §3.6 (rough Heston, pricing-side summary — this file is the evidence base) · `1993-heston-closed-form-stochastic-volatility.md` (the H = 1/2 baseline it overturns).

---

# "Volatility is Rough" — Gatheral, Jaisson & Rosenbaum (2014)

arXiv:1410.3394 | The founding paper of the rough volatility literature.

---

## 1. High-Level Summary (Executive View)

**The claim:** Log-volatility behaves like a fractional Brownian motion (fBM) with Hurst exponent H ≈ 0.1 — far below the H = 0.5 of standard Brownian motion. Volatility paths are therefore much *rougher* (more jagged, less smooth) than every mainstream stochastic volatility model assumes (Heston, SABR, Hull-White all implicitly use H = 0.5).

**The evidence:** Using high-frequency realized-variance proxies for spot volatility across DAX, Bund, S&P, NASDAQ (and ~20 other indices), the authors show that the moments of log-volatility increments scale as a clean power law in the lag Δ, with a single exponent H between roughly 0.08 and 0.20 for every asset tested. Increments are near-Gaussian at all lags.

**The model:** They propose the **Rough Fractional Stochastic Volatility (RFSV)** model — log-volatility follows a fractional Ornstein-Uhlenbeck process with H < 1/2 and an extremely slow mean-reversion speed (α ≪ 1/T), so that over any horizon of practical interest, log-vol is effectively a pure fBM.

**Three big consequences:**
1. **Long memory of volatility is likely spurious.** The RFSV model has *no* long memory, yet standard econometric tests applied to RFSV-simulated data "detect" long memory with the same parameters found in real data. A decades-old stylized fact is probably an artifact of misspecified tests.
2. **Better volatility forecasts.** A one-parameter (H!) forecasting formula derived from fBM conditional expectations beats AR and HAR forecasts, especially at 5- and 20-day horizons.
3. **Option-surface consistency.** A rough-vol model with H ≈ 0.1 naturally generates the observed power-law explosion of the ATM implied-vol skew ψ(τ) ~ τ^(H−1/2) ≈ τ^(−0.4) as expiry → 0 — no jumps required. (Fully developed in the follow-up "rough Bergomi" literature.)

**Mechanism:** They connect roughness to market microstructure — highly endogenous order flow (Hawkes processes with near-unit L¹ kernel norm, driven by HFT) combined with power-law kernels (from metaorder splitting) has a scaling limit that is a fractional process with H < 1/2.

---

## 2. Elementary Explanation (Building Intuition)

**What is volatility?** How much an asset's price wiggles. It changes over time: calm periods, stormy periods. We can't observe it directly — we estimate it from how much prices moved (realized variance).

**What does "smooth" vs "rough" mean?** Imagine tracing the daily volatility of the S&P as a line on paper.
- A *smooth* line changes direction gently (like a temperature chart).
- A *rough* line is jagged and jittery at every zoom level (like a mountain skyline made of smaller mountain skylines).

The **Hurst exponent H** (between 0 and 1) is the "roughness dial":
- H = 0.5 → ordinary Brownian motion (what stock prices themselves roughly look like, and what classic models assume for vol)
- H > 0.5 → smoother, trending, persistent
- H < 0.5 → rougher, mean-fleeing at tiny scales, anti-persistent

**The finding:** Volatility's dial is set near **H ≈ 0.1** — much rougher than anyone modeled. This holds for stock indices, bond futures, oil, gold... it appears universal.

**How did they measure it?** Simple and elegant:
1. Get a daily volatility estimate for each day.
2. For each lag Δ (1 day, 5 days, 25 days...), compute the average size of the change in log-volatility over that lag, raised to power q.
3. Plot log(average change) vs log(Δ). If it's a straight line with slope q·H, volatility scales like fBM with that H.
4. It *is* a straight line, for every q and every asset, and the slope gives H ≈ 0.1.

**Why did everyone believe vol has "long memory"?** Long memory means today's volatility stays correlated with volatility far in the future (correlations decaying as a slow power law). The authors show that a rough model with *no* long memory produces data that *fools* the standard long-memory tests. It's like a test for a disease that also comes back positive for a totally different condition — the positive results never meant what people thought.

**Why should a fund care?**
- **Forecasting:** the rough model predicts future volatility better than the industry-standard HAR model, using just one parameter. Better vol forecasts → better position sizing, hedging, and option strategy.
- **Options:** short-dated implied vol skew blows up like a power law as expiry approaches. Classic models can't reproduce this; rough vol does it automatically. Rough models price short-dated options and skew-sensitive exposures more faithfully.
- **Practical rule of thumb it recovers:** to forecast vol one week ahead, look at the last week of vol; one month ahead, look at the last month. The relevant lookback scales linearly with the forecast horizon.

---

## 3. Detailed Section-by-Section Summary

### §1 Introduction
- Log-prices modeled as dY_t = μ_t dt + σ_t dW_t; the modeling question is the dynamics of σ_t.
- Local vol (Dupire) fits the surface but has unrealistic dynamics; stochastic vol (Heston, SABR, Hull-White) has better dynamics but doesn't fit the surface; practitioners patch with LSV.
- Comte & Renault (1998) pioneered fractional stochastic volatility (FSV) with H > 1/2 to build in long memory.
- Stylized fact under attack: the empirical ATM skew term structure is well fit by ψ(τ) = A·τ^(−0.4). Fukasawa's expansion shows fBM-driven vol gives ψ(τ) ~ τ^(H−1/2), which requires **H ≈ 0.1** to match — small H is demanded by *option data* before the authors even touch time series.

### §2 Empirical Smoothness of Volatility
- **Measure:** m(q, Δ) = (1/N) Σ |log σ_kΔ − log σ_(k−1)Δ|^q. Assumption: N^(q·s_q) m(q,Δ) → b_q, i.e., s_q is the Besov/Hölder-type regularity in ℓ^q norm.
- **Volatility proxies** (spot vol is unobservable):
  - DAX & Bund futures: integrated variance 10–11am London, uncertainty-zones estimator (Robert-Rosenbaum), 1,248 days (2010–2014). Short window → close to true spot vol.
  - S&P & NASDAQ: Oxford-Man 5-min whole-day realized variance, 3,540 days (2000–2014). Whole-day integration smooths → H estimates biased *upward*.
- **Results:** log m(q,Δ) vs log Δ is linear for all q; slopes ζ_q ≈ H·q (monofractal — one exponent governs all moments).
  - H = 0.125 (DAX), 0.082 (Bund), 0.142 (S&P), 0.139 (NASDAQ)
  - Table B.1: ~21 global indices, all with ζ_q/q roughly 0.07–0.16. Also verified for crude oil and gold futures.
- **Distribution:** log-vol increments are near-Gaussian at all lags; the 1-day fitted normal rescaled by Δ^H matches longer-lag histograms — strong confirmation of the scaling.
- **Stability:** splitting the sample in halves, H stays in [0.06, 0.20]; somewhat higher in the second half (contains the 2008 crisis).
- Slight concavity in ζ_q vs q matches finite-sample fBM simulations → not significant (i.e., no evidence of genuine multifractality at these sample sizes).

### §3 The RFSV Model
- Empirics suggest log σ_(t+Δ) − log σ_t = ν(W^H_(t+Δ) − W^H_t) — but pure fBM is non-stationary.
- **Fix:** model log-vol as a stationary **fractional Ornstein-Uhlenbeck (fOU)** process with tiny mean reversion α ≪ 1/T:
  - σ_t = exp(X_t), dX_t = ν dW^H_t − α(X_t − m)dt
- **Prop 3.1 / Cor 3.1:** as α → 0, X behaves exactly like ν·W^H on [0,T] — locally you may treat log-vol as fBM.
- **RFSV vs FSV:** formally the same model; the difference is H < 1/2 & α ≪ 1/T (RFSV) vs H > 1/2 & α ≫ 1/T (FSV). FSV's H > 1/2 forces an *increasing* short-end skew term structure — flatly contradicted by data. H < 1/2 gets both time-series roughness and the decaying skew right, and matches practitioners' "mean reversion" intuition (high vol tends down, low vol tends up).
- **Autocovariance structure (the anti-long-memory result):**
  - Cov[X_t, X_(t+Δ)] = Var[X_t] − ½ν²Δ^(2H) + o(1): covariance is **linear in Δ^(2H)**, not a power-law decay in Δ. Verified beautifully on S&P data.
  - log E[σ_(t+Δ)σ_t] is also linear in Δ^(2H); a log-log plot of vol autocovariance is *not* a straight line (Fig 3.3) → no power-law decay → no long memory, in data or model.
- **Fig 3.4 (killer plot):** FSV (H=0.53, α=0.5) can't fit empirical m(2,Δ); RFSV (H=0.14, α=0) nails it.
- **§3.4 Simulation validation:** simulate RFSV (H=0.14, ν=0.3, m=−5, α=5e−4) with uncertainty-zones microstructure; re-run the estimation pipeline:
  - 1-hour window estimator → Ĥ = 0.16 (near truth)
  - 8-hour whole-day RV → Ĥ ≈ 0.18 (upward bias confirmed and quantified; Appendix C gives closed-form bias in a tractable fractional Stein-Stein analogue: smoothing over window δ multiplies m(2,Δ) by f(δ/Δ) < 1, tilting the regression slope up and the estimated vol-of-vol ν down)
  - Simulated vol paths are visually indistinguishable from S&P vol, including the fractal self-similarity across scales: from 1 day to 5 years the law's scale coefficient only grows by 1250^0.14 ≈ 2.7.

### §4 Spurious Long Memory
- Two classical detection procedures applied to both S&P data and RFSV simulations:
  1. **Andersen et al.:** scaling of V(t) = Var[∫₀ᵗ σ²ds]. Both data and simulation give log-log slope ≈ 1.86 → would (wrongly) conclude power-law autocorrelation with exponent 0.14 and long memory.
  2. **Fractional differencing:** ε_t = (1−L)^0.4 log σ_t looks like white noise in both data and simulation.
- Conclusion: these tests cannot distinguish rough-no-memory from long-memory; the long-memory "stylized fact" is unfounded. Volatility is *persistent*, but not long-memory in the power-law sense — and stated as an asymptotic autocorrelation property, the question isn't even answerable from finite data.

### §5 Forecasting
- **Log-variance predictor** (from Nuzman-Poor conditional expectation of fBM):
  - E[log σ²_(t+Δ) | F_t] = (cos(Hπ)/π) Δ^(H+1/2) ∫_{−∞}^{t} log σ²_s / ((t−s+Δ)(t−s)^(H+1/2)) ds
  - A weighted average of past log-variance with slowly decaying power-law weights. One parameter: H.
- **Variance predictor** adds a convexity correction: σ̂²_(t+Δ) = exp{ Ê[log σ²] + 2cν²Δ^(2H) }, c = Γ(3/2−H) / (Γ(H+1/2)Γ(2−2H)).
- **Horse race** vs AR(5), AR(10), HAR(3) on SPX, FTSE, Nikkei, DAX, CAC over Δ = 1, 5, 20 days (rolling 500-day windows, MSE ratio P): RFSV wins essentially everywhere, with the edge growing at longer horizons (e.g., SPX log-var Δ=20: P = 0.606 vs 0.656 HAR, 0.694 AR(10)).
- **Practical insight:** the required lookback window is linear in forecast horizon (predict a week out → weight roughly the last week; a month out → the last month).
- Limit H → 0 recovers the multifractal random walk predictor of Duchon-Robert-Vargas.

### §6 Microstructural Foundations
- Order flow modeled as a Hawkes process: λ_t = μ + Σ φ(t − J_i).
- Two universal calibration facts: ‖φ‖₁ ≈ 1 (near-critical endogeneity — most orders are reactions to other orders, i.e., HFT), and φ has a power-law tail (metaorder splitting spreads influence over long times).
- Jaisson-Rosenbaum limit theorems: nearly-unstable heavy-tailed Hawkes processes converge, at macroscopic scales, to integrated fractional processes with H < 1/2. Cumulated order flow ∝ integrated variance → volatility inherits roughness. Roughness is the macro-scale fingerprint of modern market microstructure.

### §7 Conclusion & Roadmap
- Two robust regularities: Gaussian log-vol increments + monofractal scaling E|log σ_Δ − log σ_0|^q = K_q ν^q Δ^(qH), H ∈ (0.06, 0.2).
- RFSV = FSV with H < 1/2, α ≪ 1/T; effectively α = 0 at practical horizons.
- Flags future work under the pricing measure: correlate the vol-driving BM with the price-driving BM (leverage effect) via the Mandelbrot-Van Ness representation; Fukasawa-consistent extension fits the *entire* implied vol surface (this became the **rough Bergomi** model, Bayer-Friz-Gatheral 2016).

---

## 4. Key Equations (Labeled Reference)

| # | Equation | Meaning / Role |
|---|----------|----------------|
| **E1** (their 1.1) | E[\|W^H_(t+Δ) − W^H_t\|^q] = K_q Δ^(qH) | Defining moment-scaling of fBM. K_q = q-th absolute moment of a standard Gaussian. H controls roughness; paths are Hölder-continuous of any order r < H. |
| **E2** | ψ(τ) = \|∂σ_BS/∂k\|_(k=0) ~ τ^(H−1/2) | Fukasawa: ATM skew term structure under fBM-driven vol. Empirical fit ψ(τ) = A·τ^(−0.4) ⇒ H ≈ 0.1. The bridge from option surfaces to roughness. |
| **E3** | m(q, Δ) = (1/N) Σ_k \|log σ_kΔ − log σ_(k−1)Δ\|^q | The workhorse empirical statistic. Regress log m(q,Δ) on log Δ → slope ζ_q. |
| **E4** | ζ_q ≈ H·q (monofractal) | Central empirical finding. H ≈ 0.08–0.14 depending on asset/estimator. |
| **E5** (their 3.1–3.2) | log σ_(t+Δ) − log σ_t = ν(W^H_(t+Δ) − W^H_t) ⟺ σ_t = σ̄·exp(ν W^H_t) | The simple (non-stationary) rough model implied directly by the data. |
| **E6** (their 3.3) | dX_t = ν dW^H_t − α(X_t − m)dt; X_t = ν∫_{−∞}^t e^(−α(t−s)) dW^H_s + m | Fractional Ornstein-Uhlenbeck (fOU): the stationary fix. |
| **E7** (their 3.4) | **RFSV:** σ_t = exp(X_t), with H < 1/2 and α ≪ 1/T | The model. Prop 3.1: as α → 0, X − X_0 → ν W^H uniformly on [0,T]. |
| **E8** (Cor 3.2) | Cov[X_t, X_(t+Δ)] = Var[X_t] − ½ν²Δ^(2H) + o(1) | Log-vol autocovariance is **linear in Δ^(2H)** — the signature that kills power-law long memory. Directly testable (Fig 3.1). |
| **E9** (their 3.6) | E[σ_(t+Δ)σ_t] ≈ e^(2E[X]+2Var[X]) · e^(−ν²Δ^(2H)/2) | Vol autocovariance: log-linear in Δ^(2H), not in log Δ. |
| **E10** (their 3.5) | Exact fOU autocovariance: Cov[log σ_t, log σ_(t+Δ)] = (H(2H−1)ν²)/(2α^(2H)) {e^(−αΔ)Γ(2H−1) + e^(−αΔ)∫₀^(αΔ) e^u u^(2−2H) du + e^(αΔ)∫_(αΔ)^∞ e^(−u) u^(2−2H) du} | Closed form (from Cheridito-Kawaguchi-Maejima); used to prove FSV can't fit m(2,Δ). |
| **E11** (their 5.1) | E[log σ²_(t+Δ)\|F_t] = (cos(Hπ)/π) Δ^(H+1/2) ∫_{−∞}^t log σ²_s / ((t−s+Δ)(t−s)^(H+1/2)) ds | **The forecasting formula.** Power-law-weighted average of past log-variance. Implemented as a Riemann sum. One parameter: H. |
| **E12** | σ̂²_(t+Δ) = exp{ log-var forecast + 2cν²Δ^(2H) }, c = Γ(3/2−H)/(Γ(H+1/2)Γ(2−2H)) | Variance forecast = lognormal convexity correction on E11. ν² estimated from the intercept of the log m(2,Δ) regression. |
| **E13** (their 7.2) | W^H_t = ∫₀^t (t−s)^(−γ) dW_s + ∫_{−∞}^0 [(t−s)^(−γ) − (−s)^(−γ)] dW_s, γ = 1/2 − H | Mandelbrot-Van Ness representation. The hook for option pricing: correlate this W with the price's Brownian driver → leverage effect → rough Bergomi. |
| **E14** | λ_t = μ + Σ_(J_i<t) φ(t − J_i) | Hawkes intensity for order flow. ‖φ‖₁ ≈ 1 + power-law φ ⇒ macroscopic limit is fractional with H < 1/2. |

---

## 5. Key Numbers to Remember

| Quantity | Value |
|---|---|
| Hurst exponent H (range across assets) | ~0.06–0.20; canonical H ≈ 0.1 |
| H: DAX / Bund / S&P / NASDAQ | 0.125 / 0.082 / 0.142 / 0.139 |
| Empirical ATM skew power law | ψ(τ) ≈ A·τ^(−0.4) ⟺ H ≈ 0.1 |
| Simulation params used | H=0.14, ν=0.3, m=X₀=−5, α=5×10⁻⁴ |
| Whole-day RV smoothing bias on H | ≈ +0.04 (0.14 true → ~0.18 estimated) |
| Forecast MSE ratio, SPX log-var, Δ=20d | RFSV 0.606 vs HAR 0.656 vs AR(10) 0.694 |

---

## 6. Relevance to Our Project (fund exposures, equity + options)

- **Vol forecasting engine:** E11/E12 give a one-parameter forecaster we can implement in Python against realized-variance series (pandas + a Riemann-sum kernel); natural candidate for scaling exposure/risk estimates at 1/5/20-day horizons and benchmarking against HAR.
- **Estimation pipeline:** the m(q,Δ) log-log regression is straightforward to build and gives us per-asset H and ν estimates; beware the smoothing bias (Appendix C) when using whole-day RV — prefer shorter-window integrated variance where data allows.
- **Option-side implications:** H ≈ 0.1 rationalizes short-dated skew behavior. If we later build option-exposure analytics or scenario vols, rough-vol-consistent skew extrapolation (τ^(H−1/2)) will be more faithful than flat/exponential extrapolation from classical SV models.
- **Successor papers to add here as we go:** Bayer-Friz-Gatheral "Pricing under rough volatility" (rough Bergomi, 2016); El Euch-Rosenbaum rough Heston (characteristic function, 2019); Gatheral-Jaisson-Rosenbaum follow-ups on microstructure.

---

## 7. Notation Cheat Sheet

| Symbol | Meaning |
|---|---|
| σ_t | Spot volatility (unobservable; proxied by realized/integrated variance estimates) |
| W^H_t | Fractional Brownian motion, Hurst exponent H ∈ (0,1) |
| H | Hurst/roughness exponent; H < 1/2 = rough; here H ≈ 0.1 |
| ν | Volatility-of-(log-)volatility scale |
| α, m | fOU mean-reversion speed and level; RFSV takes α ≪ 1/T |
| X_t | Log-volatility process (fOU); σ_t = e^(X_t) |
| m(q, Δ) | Empirical q-th moment of log-vol increments at lag Δ |
| ζ_q, s_q | Scaling exponent of m(q,Δ); regularity per ℓ^q norm; ζ_q ≈ H·q |
| ψ(τ) | ATM implied-vol skew as function of time-to-expiry τ |
| Δ | Lag / forecast horizon (days) |
| λ_t, φ | Hawkes intensity and kernel (order-flow model) |
| Γ(·) | Gamma function |
| P | Forecast MSE ÷ variance of target (lower = better) |
