# SPEC_ROUGH_VOLATILITY.md
## Technical Implementation Specification — Rough Volatility (RFSV) Estimation, Simulation & Forecasting for `dlab`

> **Status: SPECIFICATION — no code generated yet.** This document is a self-contained handoff
> for an AI coding agent operating in VS Code. It converts the research reviewed in the source
> conversation (Gatheral-Jaisson-Rosenbaum 2014, "Volatility is Rough") into an implementable
> plan. Per project workflow, **conceptual sign-off on the open decisions in §7 and §10 is
> required before any code touches the repository.**
>
> Companion knowledge file: `rough_volatility_reference.md` (v0.2) in the repo's reference
> registry — contains the layered paper summary, assumptions ledger (A1–A7), labeled equation
> table (E1–E15), and model-selection guide. This spec restates everything needed for
> implementation so the coding agent does not depend on it, but docstrings SHOULD cross-reference
> the A#/E# labels for continuity with the rest of the library's documentation.

---

## 1. Project Objective

### 1.1 Problem being solved

Build a **P-measure volatility module** for the `derivatives-lab` (`dlab`) quant library that:

1. **Estimates the roughness** of an asset's volatility process — the Hurst exponent `H` and
   vol-of-vol scale `ν` — from daily realized-variance (RV) time series, via the
   moment-scaling regression of Gatheral-Jaisson-Rosenbaum (GJR 2014).
2. **Simulates** fractional Brownian motion (fBM), the fractional Ornstein-Uhlenbeck (fOU)
   process, and the full Rough Fractional Stochastic Volatility (RFSV) model, including
   price paths, for validation and scenario generation.
3. **Forecasts** realized log-variance and variance at horizons Δ ∈ {1, 5, 20} trading days
   using the one-parameter RFSV kernel predictor, benchmarked against AR(p) and HAR.
4. **Replicates** the paper's key figures and validation experiments (scaling plots,
   autocovariance structure, spurious-long-memory diagnostics, proxy-smoothing bias) on
   whatever RV data the desk designates.

### 1.2 Underlying theory (compressed; full treatment in §3)

GJR 2014 shows empirically that **log-volatility behaves like fBM with H ≈ 0.1** (range
~0.06–0.20 across ~21 indices plus bond, oil, gold futures): increments are near-Gaussian
and their q-th absolute moments scale as Δ^(qH) with a single exponent (monofractal scaling).
The RFSV model — log-vol as a fractional OU process with H < 1/2 and mean-reversion speed
α ≪ 1/T — reproduces this, implies the log-vol autocovariance is **linear in Δ^(2H)** (hence
no power-law long memory; the long-memory stylized fact is an artifact of misspecified tests),
and yields a one-parameter forecaster that beats AR and HAR, with the edge growing at longer
horizons.

**Placement in dlab's two-pillar architecture:** this module is **P-measure** (physical-measure
return/vol forecasting pillar), not Q-measure pricing. It does NOT price options. Its outputs
may later inform Q-side work (rough Bergomi / rough Heston are out of scope here but the fBM
simulator is designed for reuse; see §5.6).

### 1.3 What the Python implementation should accomplish

- Given a daily RV series for an asset, produce: Ĥ, ν̂, regression diagnostics, scaling plots.
- Given (H, ν) and a history of RV, produce point forecasts of log-variance and variance at
  configurable horizons, with a rolling backtest harness computing the paper's `P` ratio
  against AR/HAR benchmarks.
- Given model parameters, simulate RFSV volatility and price paths deterministically
  (seeded), and close the validation loop: estimate H from simulated data and confirm
  recovery within documented bias bounds.
- Reproduce, exactly, the closed-form smoothing-bias results of the paper's Appendix C
  (these are the only numerically exact validation targets available — see §9.6).

### 1.4 Users, inputs, outputs

- **Users:** the ETF desk's quant research workflow (desk lead + small team). Interactive use
  via `#%%` sandbox scripts (PyCharm Scientific Mode) and eventually the Flask/SQL application
  layer (interface unresolved — §7.3).
- **Inputs:** daily RV series (date-indexed; daily close-to-close or intraday-window variance
  of log returns, **unannualized**, in daily-variance units). Source unresolved (§7.3) —
  the paper's Oxford-Man Realized Library has been discontinued.
- **Outputs:** parameter estimates with standard errors; forecast series; backtest tables
  analogous to the paper's Tables 5.1/5.2; figure suite; all reproducible from a seed.

---

## 2. Research and Source Material

### 2.1 Primary source — fully reviewed

- **Gatheral, J., Jaisson, T., Rosenbaum, M. (2014). "Volatility is Rough."**
  arXiv:1410.3394 [q-fin.ST]. PDF reviewed in full in the source conversation.
  All equations, tables (5.1, 5.2, B.1, B.2, C.1), figures (1.1–1.2, 2.1–2.7, 3.1–3.6,
  4.1–4.2, C.1–C.2), and appendices (A proofs, B estimates, C smoothing bias) are available
  to this spec and restated below where needed.

### 2.2 Referenced in the paper but NOT independently reviewed
(Flag: cited for provenance; implementation relies only on what GJR restate.)

- Comte, F., Renault, E. (1998). "Long memory in continuous-time stochastic volatility
  models." *Mathematical Finance* 8(4):291–323. [FSV model; RFSV is its H < 1/2 regime.]
- Fukasawa, M. (2011). "Asymptotic analysis for stochastic volatility: Martingale
  expansion." *Finance and Stochastics* 15(4):635–654. [Source of the ATM-skew result
  ψ(τ) ~ τ^(H−1/2); GJR cite §3.3.]
- Cheridito, P., Kawaguchi, H., Maejima, M. (2003). "Fractional Ornstein-Uhlenbeck
  processes." *Electron. J. Probab.* 8(3). [Source of the exact fOU autocovariance, E10.]
- Nuzman, C.J., Poor, V.H. (2000). "Linear estimation of self-similar processes via
  Lamperti's transformation." *J. Applied Probability* 37(2):429–452. [Theorem 4.2 is the
  source of the prediction formula E11 and conditional-variance constant `c` in E12.]
- Corsi, F. (2009). "A simple approximate long-memory model of realized volatility."
  *J. Financial Econometrics* 7(2):174–196. [HAR benchmark.]
- Andersen, Bollerslev, Diebold, Labys (2001, 2003). [Long-memory procedures replicated in
  the paper's §4; Gaussian-log-vol stylized fact.]
- Robert, C.Y., Rosenbaum, M. (2011, 2012). [Uncertainty-zones (UZ) integrated-variance
  estimator used for DAX/Bund — NOT implemented here; see §4.6 and §9.6.]
- Mandelbrot, B., Van Ness, J. (1968). [fBM definition and the Volterra representation E13.]
- Jaisson, T., Rosenbaum, M. (2013, 2014). [Hawkes scaling limits — microstructure
  foundation; context only, not implemented.]
- Duchon, Robert, Vargas (2012). [H → 0 limit of the predictor = multifractal random walk
  predictor; used only as a sanity reference.]

### 2.3 Successor / rival literature — discussed in the conversation, contents NOT reviewed
(Context for §1.2 scoping and the reuse hooks in §5.6; nothing below is implemented here.)

- Bayer, Friz, Gatheral (2016), rough Bergomi — Q-measure transplant; MC-only.
- El Euch, Rosenbaum (2016–2019), rough Heston — fractional Riccati characteristic function.
- Abi Jaber et al., lifted/Markovian kernel approximations.
- Gatheral, Jusselin, Rosenbaum (2020), quadratic rough Heston — joint SPX/VIX.
- Guyon, Lekeufack (2023), "Volatility is (mostly) path-dependent" — PDV counterposition.
- Cont, Das — critique: measured roughness partly an estimation artifact of proxy noise.
  **Implication preserved:** the module must treat Ĥ as proxy-dependent and report the
  smoothing-bias context (§3.8) alongside every estimate.

### 2.4 Established findings vs. our interpretations

- **Established (paper):** everything in §3 below labeled E1–E15; the empirical H values;
  Tables 5.1/5.2/B.1/B.2/C.1; the spurious-long-memory demonstrations; Appendix C closed form.
- **Our interpretations / decisions (conversation):** the assumptions ledger framing (A1–A7);
  the model-selection guide (RFSV for P-forecasting; HAR as robust baseline; GARCH only
  without intraday data — paper footnote 12); the decision that covariance checks regress on
  Δ^(2H) (never on log Δ); placement in dlab's P-pillar; benchmarking against the desk's
  existing GARCH(1,1) work; the reuse-for-rough-Bergomi design constraint on the fBM
  simulator. These are design choices, not results of the paper.

### 2.5 Data source status (verified during spec preparation)

The paper's public dataset, the **Oxford-Man Institute Realized Library**
(realized.oxford-man.ox.ac.uk; Heber-Lunde-Shephard-Sheppard), **has been discontinued** —
the site no longer serves data. Consequences: (a) exact replication of the paper's
2000–2014 S&P/NASDAQ vintage is not guaranteed; (b) a data source must be designated before
Phase 1 (options in §7.3): internal intraday data → compute 5-min RV in-house; a vendor RV
feed; or archived Oxford-Man snapshots (several circulate in R packages and on GitHub —
provenance must be validated). The paper's DAX/Bund inputs (QuantHouse tick data + UZ
estimator) are proprietary and out of scope regardless.

---

## 3. Mathematical Framework

### 3.0 Conventions (binding for all code)

- **Time unit:** Δ, lags, and horizons are in **trading days**. δ (proxy window) is in
  fractions of a day where used (Appendix C).
- **Volatility proxy:** daily spot variance is proxied by daily RV. Define
  `σ_t := sqrt(RV_t)` and the working series `s_t := log σ_t² = log RV_t`.
  Then `log σ_t = ½ s_t`.
- **⚠ Factor-of-2 discipline (common bug source, must be enforced in code and tests):**
  the paper's H/ν regressions are stated on `log σ`; the forecaster E11 is stated on
  `log σ² = log RV`. H is **invariant** to the ½ factor (slopes unchanged). ν is **not**:
  if the m(2,Δ) regression is run on increments of `log RV`, the intercept estimates
  `log(4ν²)`, so `ν = ½·exp(intercept/2)`; run on increments of `log σ`, the intercept
  estimates `log(ν²)`, so `ν = exp(intercept/2)`. The variance-forecast correction in E12
  uses the **log σ-scale ν** as written. Every function signature must state which scale
  its ν is on; internal canonical scale: **log σ** (ν = 1-day standard deviation of
  log-vol increments, units day^(−H); at Δ = 1 day, stdev(Δlog σ) = ν·1^H = ν).
- **Increments:** the paper uses, for each lag Δ, the average of m(q,Δ) computed over all
  Δ possible starting offsets (equivalent in effect to overlapping increments). See §6.2.
- **Parameter domain:** H ∈ (0, ½) strictly. H = ½ is a degenerate boundary for the
  forecaster (cos(Hπ) → 0); code must validate and raise.
- **Determinism:** all stochastic routines take a `numpy.random.Generator` or integer seed
  (dlab design principle #4).

### 3.1 Fractional Brownian motion (the driver)

**E1 — moment scaling (paper Eq. 1.1).** fBM (W^H_t), H ∈ (0,1), is the centered,
self-similar Gaussian process with stationary increments satisfying, for all t, Δ ≥ 0, q > 0:

    E[ |W^H_{t+Δ} − W^H_t|^q ] = K_q · Δ^(qH)

with K_q = E[|Z|^q], Z ~ N(0,1):  K_q = 2^(q/2) · Γ((q+1)/2) / √π.
(K_1 = √(2/π) ≈ 0.7979; K_2 = 1; K_3 = 2√(2/π) ≈ 1.5958.)
Sample paths are Hölder-continuous of every order r < H.

**E15 — covariance function.**

    E[W^H_t · W^H_s] = ½ ( t^(2H) + s^(2H) − |t−s|^(2H) ),   t, s ≥ 0

Consequences used in code/tests:
- Increment (fractional Gaussian noise, fGn) autocovariance at lag k (unit spacing):
  γ(k) = ½( |k+1|^(2H) − 2|k|^(2H) + |k−1|^(2H) ).
- Lag-1 increment correlation: ρ(1) = 2^(2H−1) − 1 < 0 for H < ½
  (anti-persistence; e.g. H = 0.14 ⇒ ρ(1) ≈ −0.393). **Simulator invariant test.**
- For H ≠ ½, fBM is neither Markov nor a semimartingale — no Itô calculus, no PDE. All
  algorithms below are therefore kernel/quadrature/FFT-based, not SDE-solver-based.

### 3.2 Empirical scaling statistic and (H, ν) estimation

**E3 — the workhorse statistic.** Given proxied spot vols σ_0, σ_Δ, …, σ_NΔ on a grid of
mesh Δ (days), N = ⌊T/Δ⌋:

    m(q, Δ) = (1/N) · Σ_{k=1..N} | log σ_{kΔ} − log σ_{(k−1)Δ} |^q

Working assumption (paper Eq. 2.1, A2 stationarity/ergodicity): m(q,Δ) is the empirical
counterpart of E[|log σ_Δ − log σ_0|^q], and N^(q·s_q)·m(q,Δ) → b_q identifies the Besov
regularity s_q.

**E4 — monofractal scaling (central empirical finding).** Regressing
log m(q,Δ) on log Δ gives slope ζ_q, and empirically ζ_q ≈ H·q with a single H.

**Estimation procedure (paper-literal, Confirmed):**
1. q grid: {0.5, 1, 1.5, 2, 3}. Δ grid: {1, 2, …, 30} days (paper Table B.1 convention).
2. For each (q, Δ): compute m(q,Δ) per starting offset j ∈ {0,…,Δ−1} on the subsampled
   grid, then average the Δ values (paper §2.1: "several m(q,Δ)… our final measure is the
   average").
3. OLS of log m(q,Δ) on log Δ → (ζ_q, intercept_q) with standard errors.
4. **Ĥ (headline, paper convention):** Ĥ = ζ_2 / 2. Also report ζ_q/q for all q and the
   no-intercept regression slope of ζ_q on q as a monofractality diagnostic (Proposed).
5. **ν̂:** from the q = 2 regression on **log σ** increments:
   m(2,Δ) ≈ ν²·Δ^(2H) (K_2 = 1) ⇒ ν̂ = exp(intercept_2 / 2). (Paper §5.2: "ν² is
   estimated as the exponential of the intercept of the regression of log m(2,Δ) on log Δ.")
   Apply the ¼ adjustment if computed on log RV increments (§3.0).

**Known estimator bias (A1 / Appendix C, Confirmed):** proxying spot vol by a δ-window
integrated variance biases Ĥ **up** and ν̂ **down**; closed form in §3.8. Every reported Ĥ
must carry metadata naming the proxy window used.

### 3.3 The RFSV model

**E5 — local model implied by the data (paper 3.1–3.2, non-stationary):**

    log σ_{t+Δ} − log σ_t = ν ( W^H_{t+Δ} − W^H_t )   ⟺   σ_t = σ̄ · exp(ν W^H_t)

**E6 — stationary fix, fractional Ornstein-Uhlenbeck (paper 3.3):**

    dX_t = ν dW^H_t − α (X_t − m) dt,
    X_t  = ν ∫_{−∞}^t e^{−α(t−s)} dW^H_s + m    (pathwise Riemann-Stieltjes integral)

**E7 — RFSV (paper 3.4):**  σ_t = exp(X_t), with H < ½ and α ≪ 1/T.

**Proposition 3.1 (license to set α = 0):** as α → 0,
E[ sup_{t∈[0,T]} |X_t − X_0 − ν W^H_t| ] → 0. On any practical window, treat log-vol as fBM.
All estimation and forecasting formulas below take α = 0; simulation supports α > 0 for the
validation experiments.

### 3.4 Autocovariance structure (the anti-long-memory results)

**E8 (paper Cor. 3.2):** as α → 0,

    Cov[X_t, X_{t+Δ}] = Var[X_t] − ½ ν² Δ^(2H) + o(1)

⇒ log-vol autocovariance is **linear in Δ^(2H)**. **Binding analysis rule (conversation
decision):** empirical covariance checks regress Cov on Δ^(2H) — never log Cov on log Δ.

**E9 (paper 3.6):** for small α,

    E[σ_{t+Δ} σ_t] ≈ exp( 2E[X] + 2Var[X] ) · exp( −ν² Δ^(2H) / 2 )

⇒ log of the vol autocovariance proxy is also linear in Δ^(2H); a log-log plot is NOT a
straight line (paper Fig 3.3) — there is no power-law decay, hence no long memory.

**E10 (exact fOU autocovariance, Cheridito-Kawaguchi-Maejima; paper 3.5):** for α > 0,

    Cov[log σ_t, log σ_{t+Δ}] =
      (H(2H−1)ν² / (2α^(2H))) · { e^{−αΔ} Γ(2H−1)
        + e^{−αΔ} ∫_0^{αΔ} e^u · u^{2−2H} du     [NOTE: see sign/typo caveat below]
        + e^{ αΔ} ∫_{αΔ}^∞ e^{−u} · u^{2−2H} du }

    Var[log σ_t] = ( H(2H−1) ν² / α^(2H) ) · Γ(2H−1)

**⚠ Transcription caveat (must be resolved in Phase 2, not silently):** as printed in the
arXiv v1 PDF, the integrand exponents read u^{2−2H} while the Γ(2H−1) factor and the
H(2H−1) prefactor are negative-signed quantities for H < ½ that must combine to a positive
covariance. The implementing agent must verify E10 against the original Cheridito et al.
(2003) Eq. 2.2 (restated in the paper's Appendix A.2 as a spectral integral:
Cov[X^α_{t+Δ}, X^α_t] = K ∫_R e^{iΔx} |x|^{1−2H} / (α² + x²) dx, with
K = ν² Γ(2H+1) sin(πH) / (2π)) and implement from the **spectral form**, which is
unambiguous, using the printed closed form only as a cross-check. Acceptance: the
implemented Cov must (i) be positive, (ii) satisfy Cov → Var − ½ν²Δ^(2H) as α → 0 (E8),
and (iii) reproduce m(2,Δ) = 2(Var − Cov) matching paper Fig 3.4's FSV curve shape for
(H=0.53, α=0.5) and RFSV line for (H=0.14, α→0).

**m(2,Δ) closed form (paper §3.3):**  m(2,Δ) = 2 ( Var[log σ] − Cov[log σ_t, log σ_{t+Δ}] )
— used to draw model curves against empirical m(2,Δ) (Fig 3.4 replication).

### 3.5 The RFSV forecaster

**E11 — conditional expectation of log-variance (paper 5.1; Nuzman-Poor Thm 4.2), H < ½:**

    E[ log σ²_{t+Δ} | F_t ]
      = (cos(Hπ)/π) · Δ^(H+½) · ∫_{−∞}^t  log σ²_s / ( (t−s+Δ)(t−s)^(H+½) ) ds

Equivalent lookback form (paper §5.1, substitution u = (t−s)/Δ):

    E[ log σ²_{t+Δ} | F_t ] = (cos(Hπ)/π) · ∫_0^∞  log σ²_{t−Δu} / ( (u+1) u^(H+½) ) du

**Key identity (normalization; basis of the central unit test):** for H ∈ (0, ½),

    ∫_0^∞ du / ( (u+1) u^(H+½) ) = π / cos(Hπ)

so the predictor is a **weighted average** of past log-variance: weights are positive and
integrate to exactly 1. Applied to a constant series it must return that constant.
The integrand has an integrable singularity at u = 0 (exponent H+½ < 1): the heaviest
weight sits on the most recent observations.

**Truncation (paper §5.1):** truncating the integral at u = r incurs error ≤ ε where
∫_r^∞ du/((u+1)u^(H+½)) ≤ ε·(π/cos Hπ) in normalized mass; the paper notes r = 1 (lookback
= one horizon) already gives ε ≈ 0.35 and remarks that the relevant regression window is
**linear in the forecast horizon** ("to predict one week ahead, look at the last week").
Implementation choices in §6.5.

**Notes:** the constants 2ν and C in log σ² ≈ 2νW^H + C cancel in E11 (paper footnote 11) —
the mean forecast needs **only H**. The conversation's open question "build the estimation
pipeline or the forecaster first?" was never answered by the user; the phase ordering in §8
puts estimation first because the forecaster consumes Ĥ, but this remains a human call (§10.4).

### 3.6 Variance forecast (lognormal convexity correction)

**E12 (paper §5.2):** with s = log σ² = 2νW^H + C, Nuzman-Poor give
Var[W^H_{t+Δ} | F_t] = c·Δ^(2H), hence Var[s_{t+Δ}|F_t] = 4ν²·c·Δ^(2H), and

    σ̂²_{t+Δ} = exp(  Ê[log σ²_{t+Δ}]  +  2 c ν² Δ^(2H)  ),
    c = Γ(3/2 − H) / ( Γ(H + ½) · Γ(2 − 2H) )

(the correction is ½·Var[s|F]; ν on the **log σ** scale — see §3.0). Limit sanity:
c(H→½) = Γ(1)/(Γ(1)Γ(1)) = 1 and conditional variance → Δ, matching standard BM.

### 3.7 Benchmarks and evaluation (paper §5, exact specs)

**AR(p), p ∈ {5, 10}** (coefficients via Yule-Walker — the paper used R `stats` default):

    log(σ̂²_{t+Δ}) = K^Δ_0 + Σ_{i=0..p} C^Δ_i · log(σ²_{t−i})

**HAR (paper-literal; note the paper's own index convention — sums run i = 0..5 and
0..20 INCLUSIVE, i.e., 6 and 21 terms, divided by 5 and 20):**

    log(σ̂²_{t+Δ}) = K^Δ_0 + C^Δ_0·log σ²_t
                    + C^Δ_5 · (1/5) Σ_{i=0..5}  log σ²_{t−i}
                    + C^Δ_20 · (1/20) Σ_{i=0..20} log σ²_{t−i}

Implement paper-literal as default with a flag for the standard Corsi (1/5 over 5 terms,
1/22 over 22 terms) convention (Proposed, §7.2). Coefficients by OLS. Variance-level
versions (Table 5.2) are the same regressions run on σ² rather than log σ².

**Rolling protocol:** 500-day rolling estimation window for AR/HAR coefficients; H for the
RFSV predictor computed **once per asset over the whole sample** (paper footnote 14 — flagged
as look-ahead for production use, §7.3; paper reports similar results with a moving window).

**Evaluation ratio:**

    P = Σ_{k=500..N−Δ} ( y_{k+Δ} − ŷ_{k+Δ} )²  /  Σ_{k=500..N−Δ} ( y_{k+Δ} − ȳ )²

with y = log σ² (Table 5.1) or σ² (Table 5.2) and ȳ the whole-period empirical mean.
P ∈ [0, ∞): 0 = perfect, 1 = no better than the unconditional mean.

**Published validation targets (approximate — different data vintages; see §9.5):**
SPX log-var: Δ=1: AR5 .317, AR10 .318, HAR .314, RFSV .313; Δ=5: .459/.449/.437/.426;
Δ=20: .764/.694/.656/.606. Full tables 5.1/5.2 in the paper for FTSE, N225, GDAXI, FCHI.

### 3.8 Proxy-smoothing bias (Appendix C — exact closed form; primary numeric test target)

In the tractable fractional Stein-Stein analogue (v_t = σ², dv = α_fss dW^H), proxying v by
its average over a window δ < Δ gives, with θ = δ/Δ ∈ (0, 1]:

    m^δ(2, Δ) = α_fss² · Δ^(2H) · f(θ),
    f(θ) = [ 1/((2H+1)(2H+2)) ] · (1/θ²) ·
           { (1+θ)^(2H+2) − 2 − 2θ^(2H+2) + (1−θ)^(2H+2) }

Properties (tests): f(θ) ∈ (0,1], monotone decreasing in θ, f(θ) → 1 as θ → 0 (Taylor:
(1+θ)^a + (1−θ)^a − 2 ≈ a(a−1)θ² with a = 2H+2 cancels the prefactor). Because f rises
toward 1 as Δ grows at fixed δ, the log-log regression slope steepens ⇒ Ĥ biased **up**,
intercept falls ⇒ ν̂ (α̂_fss) biased **down**.

**Exact replication target — paper Table C.1** (H = 0.14, α_fss = 0.3, Δ ∈ {1..100}):

| Estimate            | Est. α | Est. H |
|---------------------|--------|--------|
| Exact (δ = 0)       | 0.300  | 0.140  |
| UZ-like (δ = 1/24)  | 0.263  | 0.161  |
| RV-like (δ = 1/3)   | 0.230  | 0.184  |

Acceptance: reproduce to 3 decimals (pure closed-form computation + OLS; no randomness).

### 3.9 Spurious-long-memory diagnostics (paper §4)

**Procedure 1 (Andersen et al. scaling):** V(t) = Var[ Σ of RV over windows of length t ].
Compute rolling sums of RV over window t for t = 1..100 (overlapping, Proposed), take the
sample variance across windows, regress log V(t) on log t. Paper: slope ≈ 1.86 on both S&P
data and RFSV simulation ⇒ a long-memory analyst would infer autocorrelation exponent
γ = 2 − 1.86 = 0.14 — spuriously.

**Procedure 2 (fractional differencing):** ε_t = (1−L)^d log σ_t with d = 0.4;
weights π_0 = 1, π_j = π_{j−1}·(j−1−d)/j (truncate at available history). Compute ACF of
log σ_t and of ε_t with Bartlett standard-error bands (±1.96/√N adjusted:
SE(ρ̂_k) = √((1 + 2Σ_{j<k} ρ̂_j²)/N)). Paper Fig 4.2: ε_t ≈ white noise on both data and
simulation ⇒ the test cannot distinguish rough-no-memory from long memory.

### 3.10 Simulation (paper §3.4 recipes)

- **fBM / fGn:** exact Gaussian simulation. Method: **Davies-Harte circulant embedding**
  (O(N log N), exact covariance E15) with Cholesky fallback for small N or if the circulant
  eigenvalue check fails. (The paper used a spectral method at 20,000 points/day for its
  microstructure experiment; a daily grid suffices for all Phase 1–3 purposes — the
  intraday/UZ replication is out of scope, §9.6.)
- **fOU (paper footnote 8):** Euler on the drift,
  X_{(n+1)δt} = X_{nδt} + ν(W^H_{(n+1)δt} − W^H_{nδt}) + α·δt·(m − X_{nδt}).
- **Price paths (paper footnote 9):** P_{(n+1)δt} = P_{nδt}·(1 + σ_{nδt}·√δt·U_n),
  U_n iid N(0,1), independent of W^H (no leverage in GJR's experiment; a correlation hook
  is a Phase-4/rough-Bergomi extension, §5.6).
- **Reference parameter set (paper §3.4):** H = 0.14, ν = 0.3, m = X_0 = −5, α = 5×10⁻⁴,
  horizon 2,000–3,500 days.

---

## 4. Figures, Charts, and Graphics

General rule: the paper's figures are replicated **structurally** on our data / simulations;
axis values read off the paper's charts are approximations, never exact observations. Exact
numbers come only from the paper's text and tables (H values, Table 5.1/5.2/B.1/B.2/C.1,
slope 1.86, fit ψ(τ) = A·τ^(−0.4)).

| Paper figure | Shows | Variables / relationship | Reproduction recipe | Data needed | Replicable? |
|---|---|---|---|---|---|
| 1.1 | SVI-fit SPX implied-vol surface (2013-06-20) | σ_BS(k, τ) | SVI fit to option chain, 3-D surface | SPX option closes (OptionMetrics) | **No** — proprietary option data; out of scope |
| 1.2 | ATM skew term structure + power-law fit ψ(τ)=A·τ^(−0.4) | ψ(τ) vs τ | Non-parametric ATM skew per expiry, fit power law | Option surface | **No** (same); the exponent −0.4 is quotable |
| 2.1/2.2/2.4/2.5 | log m(q,Δ) vs log Δ, per q, with OLS lines (DAX/Bund/S&P/NASDAQ) | E3/E4 | §6.2–6.3 pipeline, scatter+line per q ∈ {.5,1,1.5,2,3}, Δ=1..30 | Daily RV series | **Yes** (our data; DAX/Bund UZ variant no — §9.6) |
| 2.3/2.6 | ζ_q vs q with H·q overlay | monofractality | Plot ζ_q from §6.3 against q; overlay Ĥ·q | ζ_q estimates | **Yes** |
| 2.7 | Histograms of Δlog σ at Δ∈{1,5,25,125}; normal fit (red); 1-day fit rescaled by Δ^H (blue) | A4 Gaussianity + scaling | Overlapping increments per Δ; fit N(μ̂,σ̂); rescale 1-day σ̂ by Δ^Ĥ | RV series, Ĥ | **Yes** |
| 3.1 | Autocovariance of log σ vs Δ^(2H) (linear) | E8 | Empirical autocov per Δ; x-axis Δ^(2Ĥ); OLS line | RV, Ĥ | **Yes** |
| 3.2 | log Ê[σ_{t+Δ}σ_t] vs Δ^(2H) (linear) | E9 | Empirical E[σσ] per Δ; log; x = Δ^(2Ĥ) | RV, Ĥ | **Yes** |
| 3.3 | log autocov of σ vs log Δ (NOT straight) | no power law | Log-log of Fig 3.2 quantity minus long-run mean² | RV | **Yes** |
| 3.4 | m(2,Δ): data points vs FSV curve (H=.53, α=.5) vs RFSV line (H=.14, α=0) | E10 + §3.4 | Closed-form m(2,Δ)=2(Var−Cov) from the (verified) E10/spectral form; overlay empirical | RV + E10 impl. | **Yes**, conditional on E10 verification (§3.4 caveat) |
| 3.5 | Simulated-data scaling plots, UZ vs RV estimators | A1 bias | Out of scope for the UZ branch; RV branch: simulate RFSV, daily-average proxy, rerun §6.2 | Simulation | **Partial** (RV branch yes; UZ branch no) |
| 3.6 | S&P vol path vs model vol path, 3,500 days | qualitative realism | Plot sqrt(RV) series and simulated σ_t with §3.10 params | RV + simulation | **Yes** |
| 4.1 | log V(t) vs log t, data & model (slope ≈ 1.86) | §3.9 proc. 1 | Rolling-sum variance scan + OLS | RV + simulation | **Yes** |
| 4.2 | ACF of log σ and of (1−L)^0.4 log σ with Bartlett bands, data & model | §3.9 proc. 2 | fracdiff + ACF plot | RV + simulation | **Yes** |
| C.1 | f(θ) vs θ, H = 0.14 | §3.8 | Direct evaluation of f | None (closed form) | **Yes — exact** |
| C.2 | log m^δ(2,Δ) vs log Δ for δ ∈ {0, 1/24, 1/3} with fitted lines | §3.8 bias | Closed-form curves + OLS → Table C.1 | None (closed form) | **Yes — exact** |

Tables: 5.1/5.2 (forecast P ratios) — reproducible in structure on our data; values are
approximate targets only. B.1/B.2 (per-index ζ_q, split-sample H) — reproducible in
structure for whatever asset universe is designated. Do **not** invent data to force
agreement with any printed value.

---

## 5. Proposed Python Architecture

Conforms to the existing dlab design contract (DESIGN.md): `src/` layout, numpy/scipy in
core modules, **no pandas inside core computation** (thin adapters at the edge), vectorized,
seeded `numpy.random.Generator` everywhere stochastic, cross-validation encoded as tests,
Python 3.11+, tests run via `python -m pytest`.

### 5.1 Package layout

```
src/dlab/roughvol/
├── __init__.py          # public API re-exports
├── fbm.py               # fGn/fBM covariance (E15), Davies-Harte + Cholesky simulators
├── scaling.py           # m(q,Δ) (E3), ζ_q/H/ν regressions (E4), diagnostics
├── rfsv.py              # fOU/RFSV/price simulation (§3.10); fOU autocovariance (E10,
│                        #   spectral-form implementation); model m(2,Δ) curves
├── forecast.py          # kernel weights (E11), log-variance & variance forecasts (E12)
├── benchmarks.py        # AR(p) Yule-Walker, HAR (paper-literal + Corsi flag)
├── evaluate.py          # rolling backtest harness, P ratio, forecast tables
├── diagnostics.py       # V(t) scaling, fractional differencing, ACF + Bartlett bands
├── bias.py              # Appendix C: f(θ), m^δ(2,Δ), Table C.1 reproduction
└── adapters.py          # pandas Series/DataFrame ⇄ numpy; RV schema validation;
                         #   (future) SQL loader hook — interface TBD (§7.3)
tests/
├── test_fbm.py  test_scaling.py  test_rfsv.py  test_forecast.py
├── test_benchmarks.py  test_evaluate.py  test_diagnostics.py  test_bias.py
sandbox/                 # git-ignored #%% exploratory scripts (PyCharm Scientific Mode)
docs/                    # figure outputs; links to rough_volatility_reference.md
```

### 5.2 Core data structures

- **RV input schema (adapters.py):** pandas Series, `DatetimeIndex` (trading days,
  monotone, unique), float values ≥ 0 in daily-variance units, name = asset id. Adapter
  validates, handles NaN policy (§6.1), converts to `np.ndarray` + date array for core code.
- **`ScalingFit` (dataclass, scaling.py):** per-q arrays of (Δ, m), ζ_q, intercepts, SEs,
  R²; headline `H` (= ζ_2/2), `nu` (log σ scale), `nu_scale` literal ("log_sigma"),
  q_grid, delta_grid, proxy metadata (window δ, estimator type), monofractality slope.
- **`ForecastResult` (forecast.py):** point forecasts (log-variance and variance), horizon,
  H, ν used, truncation config, weight diagnostics (truncated mass, renormalized flag).
- **`BacktestTable` (evaluate.py):** P ratios by (asset, horizon, model), aligned to the
  paper's Table 5.1/5.2 layout.

### 5.3 Key function contracts (signatures indicative, not final)

- `fbm.fgn_autocov(k, H)` / `fbm.fbm_cov(t, s, H)` → float/array (E15).
- `fbm.simulate_fgn(n, H, rng) -> np.ndarray` — Davies-Harte; raises on eigenvalue
  failure unless `fallback="cholesky"`.
- `scaling.m_q_delta(log_sigma, q_grid, delta_grid) -> np.ndarray[(Q, D)]` — paper's
  offset-averaged estimator (§6.2).
- `scaling.fit_scaling(log_sigma, q_grid, delta_grid) -> ScalingFit`.
- `rfsv.simulate(n_days, H, nu, m, alpha, x0, rng, steps_per_day=1) -> (sigma, price?)`.
- `rfsv.fou_autocov(delta, H, nu, alpha) -> float` — spectral-form E10 (§3.4 caveat).
- `forecast.kernel_weights(H, horizon, n_lags, renormalize=True) -> np.ndarray` — cached
  per (H, Δ, K); per-bucket quadrature (§6.5).
- `forecast.predict_log_var(log_rv_history, H, horizon, **trunc) -> float`.
- `forecast.predict_var(log_rv_history, H, nu_log_sigma, horizon, **trunc) -> float` (E12).
- `benchmarks.fit_ar(y, p)` (Yule-Walker), `benchmarks.fit_har(y, horizon, convention)`.
- `evaluate.rolling_backtest(series, models, horizons, window=500) -> BacktestTable`.
- `bias.f_theta(theta, H)`, `bias.table_c1() -> dict` (exact reproduction).
- `diagnostics.vt_scan(rv, t_max=100)`, `diagnostics.fracdiff(x, d=0.4)`,
  `diagnostics.acf_bartlett(x, max_lag)`.

### 5.4 Dependencies

- **Core:** `numpy`, `scipy` (special: `gammaln` for K_q, c, f(θ); `integrate.quad` for
  kernel buckets and the E10 spectral integral; `fft` for Davies-Harte).
- **Edge:** `pandas` (adapters, evaluate tables), `matplotlib` (plots), `pytest` (tests).
- **Optional, pending approval (§7.2/§10.4):** `statsmodels` for AR Yule-Walker and ACF
  cross-checks. Default plan: implement Yule-Walker directly in numpy (Levinson-Durbin,
  ~30 lines) to honor the numpy/scipy-only core rule, and use statsmodels only inside
  tests as an independent cross-check if approved.

### 5.5 Module dependency graph

`fbm` → (`rfsv`, tests) ; `scaling` ← `adapters` ; `rfsv` ← `fbm` ;
`forecast` ← (`scaling` for ν̂ provenance only — no import cycle: forecast takes plain
floats) ; `benchmarks` standalone ; `evaluate` ← (`forecast`, `benchmarks`, `adapters`) ;
`diagnostics`, `bias` standalone ; `plots` (if added) ← everything, application layer.

### 5.6 Reuse hooks (future projects — do not implement now, do not preclude)

- `fbm.py` must expose the **fGn increments** (not only fBM levels) and accept arbitrary
  grid spacing — the rough Bergomi Volterra kernel work (future SPEC) will reuse the
  Gaussian machinery; a hybrid-scheme (Bennedsen-Lunde-Pakkanen) simulator would slot in
  beside Davies-Harte.
- Price-path simulation takes an optional correlation parameter stub (default None ⇒ GJR's
  independent case) so leverage can be added without an API break.
- `evaluate.py`'s model interface (callable: history → forecast) must be generic enough to
  wrap the desk's existing GARCH(1,1) implementation as one more benchmark (integration
  details unresolved, §7.3).

---

## 6. Implementation Logic

### 6.1 Data preparation (adapters.py)

- **Inputs:** raw RV series (pandas), NaN/zero policy flag.
- **Process:** validate schema; drop or forward-fill NaN per policy (default: drop, with a
  count warning — Proposed); **floor-and-flag** RV ≤ 0 (log undefined): default drop with
  warning; compute `sigma = sqrt(rv)`, `log_sigma = 0.5*log(rv)`, `s = log(rv)`.
- **Outputs:** aligned numpy arrays + metadata (asset, span, proxy window δ, estimator type).
- **Edge cases:** gaps around holidays (trading-day index assumed contiguous in *position*,
  not calendar time — lags are positional); duplicated dates (raise); series shorter than
  `max(delta_grid)·10` (raise — regression unreliable).
- **Validation:** round-trip adapter test; known small fixture.

### 6.2 m(q, Δ) estimator (scaling.py) — *established method*

- **Inputs:** `log_sigma` (length T), q_grid, delta_grid.
- **Process (paper-literal):** for each Δ, for each offset j ∈ {0..Δ−1}: take the
  subsampled series log σ_{j}, log σ_{j+Δ}, …; form absolute increments; raise to q;
  average; then average the Δ offset values. Vectorized equivalently: compute all
  overlapping increments d_t = |log σ_{t+Δ} − log σ_t| once per Δ, then m(q,Δ) is (up to
  端 end-effects of order Δ/T) the mean of d^q — implement the offset-average exactly and
  unit-test that the overlapping shortcut agrees within end-effect tolerance.
- **Outputs:** matrix m[q, Δ] > 0.
- **Edge cases:** Δ ≥ T/10 (exclude, warn); d = 0 entries (allowed; contribute 0^q = 0 for
  q > 0); q = 0 excluded by design.
- **Numerical:** compute in log-space only at the regression step; no overflow risk for
  q ≤ 3 on log-vol magnitudes.
- **Validation:** on simulated fGn with known (H, ν): log m(q,Δ) vs log Δ slope within
  Monte-Carlo tolerance of qH (tolerance documented from repeated-seed experiments,
  Phase 2); K_q intercept check: m(q,Δ)·Δ^(−qH) ≈ K_q ν^q.

### 6.3 (H, ν) estimation (scaling.py) — *established method*

- **Inputs:** m matrix, grids.
- **Process:** per q, OLS of log m on log Δ (with intercept) → ζ_q, intercept, SE, R².
  Ĥ = ζ_2/2 (paper convention). ν̂ = exp(intercept_2/2) on the log σ scale (adjust ¼ if
  s-scale, §3.0). Monofractality diagnostic: no-intercept OLS of ζ_q on q; report spread
  of ζ_q/q.
- **Outputs:** `ScalingFit`.
- **Edge cases:** R² < threshold (default 0.95, Proposed) ⇒ warn "scaling law questionable";
  Ĥ ∉ (0.02, 0.45) ⇒ warn and refuse to feed the forecaster without an override flag
  (forecaster domain H ∈ (0, ½)).
- **Validation:** closed-loop recovery on simulation (§8 Phase 2); split-sample stability
  check mirroring paper Table B.2.

### 6.4 Simulators (fbm.py, rfsv.py) — *established methods*

- **Davies-Harte:** build circulant embedding of the fGn autocovariance (from E15), FFT,
  check eigenvalues ≥ 0 (raise/fallback otherwise), synthesize exact Gaussian sample, cumsum
  → fBM. All draws from the passed Generator.
- **fOU/RFSV/price:** per §3.10, Euler drift + exact fGn increments; `steps_per_day`
  default 1 (the paper's 20k/day is only needed for the out-of-scope UZ experiment).
- **Edge cases:** n = 1; H near 0 (covariance near-degenerate — Cholesky jitter fallback);
  memory for large N (Davies-Harte is O(N log N) / O(N) memory — fine to 10⁷).
- **Validation:** sample autocovariance vs E15 within SE; lag-1 increment correlation
  ≈ 2^(2H−1) − 1; E1 moment scaling for q ∈ {1, 2, 3}; increment Gaussianity (Jarque-Bera
  as a loose sanity, not a hard gate); fOU → fBM as α → 0 (numerical Prop 3.1: sup-distance
  shrinks with α).

### 6.5 Forecast kernel (forecast.py) — *established formula, Proposed discretization*

- **Inputs:** s-history (log RV, most recent last), H, horizon Δ (days), truncation
  config (n_lags K or lookback multiple r with K = ⌈r·Δ⌉… see below), renormalize flag.
- **Process:**
  1. Weight construction: bucket k (daily observation s_{t−k}) corresponds to
     u ∈ [k/Δ, (k+1)/Δ). Exact per-bucket mass
     w_k = ∫_{k/Δ}^{(k+1)/Δ} du / ((u+1) u^(H+½)) via `scipy.integrate.quad`
     (handles the integrable singularity in bucket 0; if quad struggles at 0, substitute
     u = v^(1/(½−H)) analytically to remove it). Multiply by cos(Hπ)/π. Cache per
     (H, Δ, K).
  2. Truncation: default K = ⌈r·Δ⌉ with r a config default (Proposed: r chosen so the
     truncated normalized mass ≥ 0.95 — note this implies r ≫ 1 and therefore a lookback
     many times the horizon; the paper's r = 1/ε = 0.35 trade-off is the alternative.
     **Decision for sign-off**, §10.4.)
  3. Renormalization: default `renormalize=True` ⇒ weights scaled to sum exactly to 1
     (preserves the weighted-average property under truncation; Proposed).
  4. Forecast: ŝ_{t+Δ} = Σ_k w_k · s_{t−k}. Variance forecast: exp(ŝ + 2cν²Δ^(2H)) with
     c from §3.6 via `gammaln` (compute in log space: exp(gammaln(1.5−H) − gammaln(H+0.5)
     − gammaln(2−2H))).
- **Outputs:** `ForecastResult`.
- **Edge cases:** history shorter than K (either renormalize over available lags with a
  warning, or raise — default: renormalize+warn, Proposed); H → ½ (raise, §3.0); NaN in
  history window (raise); overflow guard on exp (clip exponent, warn — variance forecasts
  of extreme log inputs).
- **Validation:** **weights sum to 1** after renormalization and, untruncated-limit, the
  raw sum × cos(Hπ)/π → 1 (identity §3.5) — primary unit test; constant-series fixed
  point; weight positivity and monotone decay beyond bucket 0; H → 0 behavior approaches
  the MRW kernel form 1/((u+1)√u)·(1/π) (qualitative shape test).

### 6.6 Benchmarks (benchmarks.py) — *established specs*

- AR(p): Levinson-Durbin Yule-Walker on the demeaned series; forecast per §3.7; p ∈ {5,10}.
- HAR: OLS with the paper-literal regressor construction (and the Corsi-standard flag).
- **Edge cases:** near-unit-root Yule-Walker instability (condition warning); window with
  NaN (drop rows, warn).
- **Validation:** AR coefficients match statsmodels (if approved) or hand-computed fixtures;
  HAR on synthetic data with known coefficients recovers them; both reduce sensibly on
  white-noise input (coefficients ≈ 0, P ≈ 1 out of sample).

### 6.7 Backtest harness (evaluate.py) — *established protocol*

- Rolling 500-day window re-fit for AR/HAR at each step; static whole-sample H for RFSV
  (paper-literal; rolling-H option behind a flag — look-ahead caveat §7.3); forecasts at
  Δ ∈ {1, 5, 20}; P ratio per §3.7 with the whole-period mean in the denominator
  (paper-literal — note this mean itself embeds look-ahead; preserve for comparability,
  flag in output metadata).
- **Validation:** perfect-foresight model ⇒ P = 0; unconditional-mean model ⇒ P = 1
  (up to the denominator convention); on RFSV-simulated data, RFSV forecaster beats AR and
  HAR at Δ = 20 (qualitative acceptance, repeated seeds).

### 6.8 Diagnostics (diagnostics.py) and bias (bias.py) — *established*

Per §3.9 and §3.8. bias.py is pure closed-form + OLS; diagnostics run on both the real
series and a matched RFSV simulation and emit the paired plots (Fig 4.1/4.2 structure).

---

## 7. Assumptions and Open Questions

### 7.1 Confirmed (paper or explicit conversation decisions)

1. Model: RFSV per E5–E7; analysis regime α = 0; H ∈ (0, ½); canonical H ≈ 0.1.
2. Estimation: m(q,Δ) with q ∈ {0.5,1,1.5,2,3}, Δ = 1..30, offset-averaged; Ĥ = ζ_2/2;
   ν̂ from the q=2 intercept (log σ scale).
3. Covariance analysis regresses on Δ^(2H), never log Δ (conversation decision; E8/E9).
4. Forecaster E11 (sole parameter H) and variance correction E12 with
   c = Γ(3/2−H)/(Γ(H+½)Γ(2−2H)); ν on log σ scale.
5. Benchmarks: AR(5), AR(10) via Yule-Walker; HAR with the paper's literal index
   convention; rolling 500-day windows; P-ratio evaluation; horizons {1, 5, 20}.
6. Known estimator bias: Ĥ biased up / ν̂ down by proxy smoothing; Appendix C closed form
   and Table C.1 are exact; every Ĥ reported with proxy metadata.
7. Simulation recipes and reference parameters (H=0.14, ν=0.3, m=X₀=−5, α=5e−4).
8. Placement: P-measure pillar of dlab; module does not price options; Q-side successors
   out of scope with reuse hooks only (§5.6).
9. Conformance to dlab DESIGN.md: src layout, numpy/scipy core, pandas at edges, seeded
   Generators, `python -m pytest`, Python 3.11+.
10. Spurious-long-memory diagnostics per §3.9, run on data and matched simulation.

### 7.2 Proposed (reasonable defaults requiring validation/sign-off)

1. σ_t := sqrt(daily RV); work in s = log RV for forecasting; factor-of-2 rules of §3.0.
2. Overlapping-increment shortcut accepted where it matches the offset-average within
   end-effect tolerance (tested).
3. Kernel weights: exact per-bucket quadrature; truncation by normalized-mass ≥ 0.95
   (vs the paper's short-lookback r = 1 / ε = 0.35 trade-off); renormalize to sum 1.
4. Davies-Harte as primary simulator; Cholesky fallback; daily grid default.
5. HAR default = paper-literal convention, Corsi-standard behind a flag.
6. Yule-Walker implemented in numpy (Levinson-Durbin); statsmodels only as a test oracle
   if the dependency is approved.
7. R² warning threshold 0.95 on scaling fits; Ĥ guardrail (0.02, 0.45) before forecasting.
8. NaN policy: drop with warning; RV ≤ 0: drop with warning.
9. V(t) scan with overlapping windows, t = 1..100.
10. E10 implemented from the spectral integral, printed closed form used only as
    cross-check (§3.4 caveat).

### 7.3 Unresolved (missing information that could materially change the implementation)

1. **RV data source.** Oxford-Man Realized Library is discontinued (verified). Options:
   compute 5-min RV from the desk's intraday data; vendor feed; archived Oxford-Man
   snapshot (provenance check required). Affects §6.1 adapters and all acceptance targets.
2. **Asset universe.** SPY/SPX presumed central (buffer-fund underlier) but not decided;
   per-asset H refresh cadence (static vs rolling) undecided — static replicates the paper
   but embeds look-ahead for production.
3. **Overnight variance treatment** (whole-day RV vs intraday-window IV vs close-to-close
   scaling) and whether realized kernel is preferred over RV (paper's Table B.2 used rk).
4. **Output conventions** for desk consumption: annualization, vol vs variance units,
   report format.
5. **Integration interfaces:** SQL/Flask loader for adapters.py; wrapping the existing
   GARCH(1,1) implementation into evaluate.py's model interface.
6. **Dependency approval:** statsmodels (test-only) yes/no.
7. **Build-order confirmation:** estimation pipeline first (as phased here) vs forecaster
   first — explicitly left open by the user in the source conversation.
8. **E10 transcription check** against Cheridito et al. (2003) (§3.4) — a verification
   task, resolvable in Phase 2 without external data.
9. Whether Fig 1.1/1.2 (option-surface) replication is ever in scope (would require an
   option-data pipeline that belongs to dlab's Q-pillar, not this module).

**Do not silently fill any of the above; surface them at the §10.4 review gates.**

---

## 8. Implementation Priorities

### Phase 1 — Minimal working implementation
**Deliverables:** `fbm.py`, `scaling.py`, `adapters.py`; CLI/sandbox script that ingests
one RV series and emits (Ĥ, ν̂, ScalingFit) + the Fig 2.4/2.6-style plots.
**Acceptance:**
- Davies-Harte simulator passes covariance/correlation/moment tests (§6.4).
- Closed loop: simulate fBM log-vol with H ∈ {0.10, 0.14, 0.30}, ν = 0.3, T = 3,500;
  estimator recovers H within a tolerance established by 100-seed experiments and
  **documented** (expected order |Ĥ−H| ≲ 0.02 at this T; the measured spread is itself a
  deliverable).
- On the designated real series: straight-line scaling fits with R² ≥ 0.95 per q and
  ζ_q/q spread consistent with monofractality; Ĥ lands in the paper's (0.06, 0.20) band
  (if it doesn't, that is a finding to report, not an error to force).

### Phase 2 — Mathematical and statistical validation
**Deliverables:** `rfsv.py`, `bias.py`; the E10 verification note (§3.4); the bias
closed-loop experiment.
**Acceptance:**
- **Table C.1 reproduced exactly to 3 decimals** (0.300/0.140; 0.263/0.161; 0.230/0.184).
- fOU → fBM convergence (Prop 3.1) demonstrated numerically.
- E10 spectral implementation satisfies positivity, the α → 0 limit (E8), and reproduces
  Fig 3.4's qualitative FSV-vs-RFSV separation; verification note resolves the §3.4 caveat.
- RFSV simulation + daily-average proxy + Phase-1 estimator reproduces the documented
  upward H bias (≈ +0.02 to +0.04 for the paper's parameterization).

### Phase 3 — Forecasting, benchmarks, backtest
**Deliverables:** `forecast.py`, `benchmarks.py`, `evaluate.py`; backtest tables in the
Table 5.1/5.2 layout for the designated asset(s), including the desk GARCH wrapper if the
interface is resolved.
**Acceptance:**
- Weight-normalization identity test passes to 1e−10; constant-series fixed point exact.
- On RFSV-simulated data (known H): RFSV forecaster P < HAR P < AR P at Δ = 20 across
  repeated seeds (majority criterion documented).
- On real data: P ratios produced for all (model, horizon) cells; values compared to the
  paper's Table 5.1/5.2 as **approximate** references with vintage caveats in the output.

### Phase 4 — Replication, visualization, reporting
**Deliverables:** `diagnostics.py`, figure suite (every "Yes" row of §4), split-sample H
table (B.2 analogue), a generated markdown/HTML report, docstring cross-references to
A#/E# labels, CHANGELOG entry, and documented reuse hooks (§5.6) for the future rough
Bergomi SPEC.
**Acceptance:** all replicable figures render from one seeded driver script; V(t) slopes
and fracdiff ACFs produced for data and matched simulation side by side; report builds
clean; `python -m pytest` fully green.

---

## 9. Verification and Testing

### 9.1 Unit tests (pytest; deterministic seeds)
- `test_fbm`: E15 covariance values; fGn autocov formula vs direct E15 differences;
  lag-1 correlation = 2^(2H−1) − 1; Davies-Harte eigenvalue check path; Cholesky fallback
  equivalence in distribution (KS on small n, fixed seed tolerance).
- `test_scaling`: m(q,Δ) on hand-computed micro-fixtures; offset-average vs overlapping
  shortcut agreement; regression slope/intercept on synthetic exact-power-law inputs;
  ν scale conversions (log σ vs log RV ⇒ factor 2 on ν, slope unchanged).
- `test_forecast`: weight positivity; normalization identity (§3.5) to 1e−10; constant
  fixed point; truncation-mass accounting; c(H) values incl. c(½−ε) → 1; H = ½ raises;
  log-space Γ computation matches scipy.special.gamma for safe H.
- `test_rfsv`: fOU Euler vs closed-form stationary variance (α > 0, long run); α → 0
  sup-distance decreasing (Prop 3.1); E10 spectral vs α→0 limit (E8).
- `test_bias`: f(θ) limits (→1 as θ→0; monotone ↓; f(1) closed value); **Table C.1 exact**.
- `test_benchmarks`: Yule-Walker vs fixture (and statsmodels oracle if approved); HAR
  coefficient recovery on synthetic; both conventions produce documented different
  regressor matrices.
- `test_evaluate`: P = 0 perfect / P = 1 mean-forecast identities; table shape.
- `test_diagnostics`: fracdiff weights recursion (π_j signs/sum behavior); Bartlett SE
  formula; V(t) slope = 2 on iid RV (variance of sum of iid scales ~ t ⇒ slope 1 — careful:
  Var[Σ_{i≤t} rv_i] = t·Var[rv] for iid ⇒ slope **1**; encode that iid fixture target).

### 9.2 Numerical sanity checks
- E1 moment scaling on simulated paths, q ∈ {1,2,3}, within MC bands.
- Simulated log-vol increment histograms vs normal fit (Fig 2.7 structure) — visual +
  Jarque-Bera soft gate.
- Empirical autocov of simulated RFSV linear in Δ^(2H) (E8), R² gate.
- exp-overflow guards exercised with extreme inputs.

### 9.3 Edge cases
Zero/negative RV; NaN runs; T < 10·max Δ; Δ near T; H near 0 and near ½; α = 0 exactly in
simulation (pure fBM path); history shorter than kernel truncation; single-asset vs
vectorized batch calls.

### 9.4 Invariants and identities
m(q,Δ) ≥ 0; ζ_q non-decreasing in q; kernel weights ≥ 0, Σ = 1; f(θ) ∈ (0,1]; Ĥ invariant
to the ½ log-RV factor; P ratio denominator convention stable across models within one table.

### 9.5 Benchmark examples / research validation targets
- **Exact:** Table C.1 (closed form). The only exact numeric replication available.
- **Approximate (structure + ballpark only; data vintage differs):** H ≈ 0.14 for S&P-like
  series; ζ_q/q spread per Table B.1 (0.07–0.16 band); Table 5.1/5.2 P-ratio orderings
  (RFSV ≤ HAR ≤ AR, gap widening with Δ); V(t) slope ≈ 1.86 on S&P-like data; fracdiff
  (d = 0.4) whitening per Fig 4.2.
- Split-sample H stability per Table B.2 pattern (second half ≥ first for crisis-spanning
  samples) — qualitative.

### 9.6 Exact replication impossible (do not attempt; document in report)
- DAX/Bund results: proprietary QuantHouse tick data + uncertainty-zones estimator
  (Robert-Rosenbaum) — out of scope.
- Figures 1.1/1.2: OptionMetrics SPX option data — out of scope for this module.
- The paper's exact Oxford-Man 2000–2014 vintage: library discontinued; any archived copy
  must be provenance-checked before being treated as the same dataset.
- R `stats` Yule-Walker internals: minor numeric differences vs our implementation are
  expected and acceptable.

---

## 10. Coding Agent Handoff

### 10.1 Recommended execution order
1. Read `rough_volatility_reference.md` (v0.2) and this spec end-to-end.
2. **STOP — request human sign-off** on §10.4 decisions (project rule: no repo code
   before conceptual sign-off).
3. Phase 1: `fbm.py` → tests → `scaling.py` → tests → `adapters.py` (file/CSV loader only;
   SQL stub) → sandbox demo on designated data.
4. Phase 2: `bias.py` (fastest exact win: Table C.1) → `rfsv.py` → E10 verification note →
   bias closed loop.
5. Phase 3: `forecast.py` (weights + identities first) → `benchmarks.py` → `evaluate.py` →
   backtest tables.
6. Phase 4: `diagnostics.py` → figure/report driver → CHANGELOG + docs cross-links.

### 10.2 Critical dependencies
numpy, scipy (special, integrate, fft), pandas (edge), matplotlib (plots), pytest.
statsmodels **only if approved** and only as a test oracle. Python 3.11+. Tests invoked as
`python -m pytest` (Windows/Anaconda PATH constraint). `.venv` + `pip install -e .`.
Sandbox scripts use `#%%` cells and live in git-ignored `sandbox/`.

### 10.3 Major technical risks
1. **Kernel discretization accuracy** near the u = 0 singularity (mitigate: exact
   per-bucket quadrature + the Σw = 1 identity test).
2. **Factor-of-2 unit bugs** (log σ vs log RV ν scales) — mitigated by the §3.0 contract
   and dedicated conversion tests.
3. **E10 transcription ambiguity** — mitigated by spectral-form implementation + the
   three-part acceptance in §3.4.
4. **Data availability/provenance** (Oxford-Man discontinued) — Phase 1 can complete on
   simulation alone; real-data acceptance gates on §7.3.1 resolution.
5. **Estimator-bias misreading**: Ĥ is proxy-dependent (A1; Cont-Das critique). Mitigate:
   mandatory proxy metadata on every estimate; bias context auto-attached to reports.
6. **Look-ahead in the paper-literal backtest** (whole-sample H and mean) — acceptable for
   replication, flagged in outputs; production use requires the rolling-H variant.
7. Davies-Harte eigenvalue failure for unusual (H, N) — Cholesky fallback implemented.

### 10.4 Decisions requiring human review (sign-off gates)
1. RV data source and asset universe (§7.3.1–.3).
2. Build order confirmation (estimation-first phasing vs forecaster-first — user's open
   question).
3. Kernel truncation policy (mass ≥ 0.95 long-lookback vs paper's r = 1 short-lookback)
   and renormalization default.
4. HAR convention default; statsmodels approval.
5. Static vs rolling H for any use beyond paper replication.
6. Output/annualization conventions for desk consumption; Flask/SQL adapter interface.
7. Any deviation discovered during the E10 verification (§3.4).

### 10.5 Definition of completion
- All four phases' acceptance criteria met; `python -m pytest` green with coverage over
  every module in §5.1.
- Table C.1 reproduced exactly; closed-loop H recovery documented with measured tolerance.
- Backtest tables generated for at least one designated asset at Δ ∈ {1, 5, 20} for
  RFSV/AR(5)/AR(10)/HAR (plus GARCH wrapper if interface resolved), with vintage caveats.
- Full replicable-figure suite renders from one seeded driver; report builds.
- Docstrings cross-reference A#/E# labels; `rough_volatility_reference.md` CHANGELOG
  updated; reuse hooks (§5.6) documented for the forthcoming rough-Bergomi SPEC.
- All §7.3 unresolved items either resolved with recorded decisions or explicitly carried
  forward — none silently assumed.

---

*End of specification. Prepared for handoff from the dlab Derivatives Library research
conversation; companion reference: `rough_volatility_reference.md` v0.2.*
