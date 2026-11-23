# SPEC_heston_pq_box_rates.md
## Technical Implementation Specification — Heston Stochastic-Volatility Pricing, P-vs-Q Measure Framework, and Box-Spread Market-Rate Engine

> **Audience:** an AI coding agent operating in VS Code / Visual Studio on the `derivatives-lab` (`dlab`) Python repository.
> **Mandate:** understand the research below, produce an implementation plan, then write production-quality Python. **Do not begin coding until the repository inventory step in §10 is complete and the human-review decisions in §7/§10 are resolved.**
> **Provenance:** distilled from a research conversation covering (a) a full read of Heston (1993), (b) a P-measure vs. Q-measure foundational framework, and (c) a box-spread funding-rate analysis (theoretical discounting vs. market-sourced rates). Companion reference documents exist in the repo (`heston_1993_reference.md`, `p_vs_q_measures_reference.md`, `quant_finance_paper_reference.md`); this spec is self-contained but those files are authoritative for narrative depth.

---

## 1. Project Objective

### 1.1 Problem being solved
Three connected capabilities for a fund derivatives library used to price options and aggregate exposures across equity and option books (buffer/cap defined-outcome funds built from four-leg European FLEX option structures):

1. **Heston stochastic-volatility engine (Q-measure):** semi-analytic European option pricing via characteristic functions, surface calibration, and an extended Greek set (four-way vega: spot variance, long-run variance, skew, vol-of-vol) that a flat Black-Scholes vega cannot express.
2. **Measure-aware risk architecture (P×Q seam):** strict separation of Q-objects (prices, Greeks, calibrated parameters) from P-objects (forecasts, scenarios), composed in an exposure pipeline — *Q builds the payoff function; P supplies the distribution of inputs* — plus a nightly **variance-risk-premium (VRP) monitor** = model-free implied variance minus a P-forecast of realized variance.
3. **Box-spread rate engine:** compute implied funding rates from traded/quoted European box spreads via a market-source waterfall (firm quotes → recent prints with staleness decay → published box indexes → dealer runs), and report deviations against theoretical discount curves (Treasury / OIS / SOFR), decomposed by cause.

### 1.2 Underlying theory (compressed)
- **Heston (1993):** spot follows GBM with stochastic variance; variance follows a mean-reverting square-root (CIR) process correlated with spot. The affine structure yields a closed-form characteristic function; a Fourier inversion gives in-the-money probabilities and hence prices. Correlation ρ generates return **skewness** (the equity skew); vol-of-vol σ generates **kurtosis** (the smile). The volatility risk premium λ folds into risk-neutral parameters κ\* = κ + λ, θ\* = κθ/(κ + λ), so option calibration identifies only starred (Q) parameters.
- **P vs. Q:** Q-probabilities = P-probabilities × a state-dependent fear weight (stochastic discount factor). Girsanov: measure change shifts drifts only; volatility (quadratic variation) is measure-invariant — the license for comparing Q-calibrated parameters to P-realized/forecast variance. The wedge, E^Q[variance] − E^P[variance], is the VRP. Prices alone cannot split P from fear (joint unidentifiability); time series supplies the P leg.
- **Box spreads:** a European box (long call spread + short put spread, same strikes) pays exactly K₂ − K₁ in every state — a deterministic payoff, so measure is irrelevant and the instrument is a synthetic zero-coupon bond. Its price encodes a **traded funding rate**. A "theoretical" box price is nothing but a discount-curve choice; persistent model-below-market deviations are explained by Treasury convenience yield, overnight-vs-term structure, dealer balance-sheet costs, segmentation, and margin plumbing — not by credit risk (OCC-cleared) and not by P-vs-Q probability effects.

### 1.3 What the Python implementation should accomplish
- Price European calls/puts under Heston with the numerically **stable** characteristic function; vectorized over strikes; CF cached per (maturity, parameter set).
- Calibrate (κ\*, θ\*, σ, ρ, v₀) to implied-vol surfaces; expose identifiability diagnostics.
- Produce bump-and-revalue Greeks including the four-way vega, plus a **recalibration decomposition** of day-over-day Greek changes into market-moved vs. calibration-moved components.
- Compute model-free implied variance from option strips; compute VRP per maturity against an external P-forecast (GARCH) interface; persist with measure-provenance labels.
- Compute two-sided (borrow/lend) box-implied rates from leg quotes; run the source waterfall with QC; report theo-vs-market deviation by tenor.
- Reproduce Heston (1993) Figures 1–4 and the Table 1 parameter study as validation artifacts.

### 1.4 Users, inputs, outputs
- **Users:** the fund desk (exposure aggregation across equity + option books), research sessions, downstream Flask/SQL dashboards.
- **Inputs:** option chains (bid/ask/last, strikes, expiries), spot/forward, discount curves, dividend/carry inputs, GARCH realized-variance forecasts (existing external repo), box-market data (quoted spread book, complex order book, published box indexes, dealer runs).
- **Outputs:** prices, implied vols, calibrated parameter sets (timestamped), Greek vectors (dollarized at the application layer), VRP time series per maturity, box rate curves (bid/mid/offer per tenor), deviation reports, figure-replication notebooks/scripts.

### 1.5 Repository context (critical)
Target repo: `derivatives-lab`, package `dlab`, Python 3.11+, `numpy`/`scipy` only inside model code (pandas stays at the application layer), tests via `python -m pytest` (Windows Anaconda PATH conflict makes bare `pytest` unreliable), `#%%` cell-style sandbox scripts in a git-ignored `sandbox/` folder, PyCharm Scientific Mode + `.venv` + `pip install -e .` locally. A **Phase-1 pricing layer already exists** (reported v0.2.0, 43 passing tests: Black-Scholes, binomial, Monte Carlo, finite difference, BAW/Bjerksund-Stensland, Merton jump-diffusion, Heston CF pricer using a Lewis-style single integral with a trap-free CF, implied-vol solver) and a `dlab.measures` module already implements Breeden-Litzenberger Q-density, model-free implied variance, VRP, and the Heston Eq.-27 parameter transforms. **The agent's first action is an inventory of the existing codebase (§10, step 0); this spec extends, cross-validates, and productionizes — it does not license duplication.**

---

## 2. Research and Source Material

### 2.1 Reviewed in full (primary source available)
| Source | Details | Used for |
|---|---|---|
| **Heston, S. L. (1993).** "A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options." *Review of Financial Studies* 6(2), 327–343. | PDF read in full during the conversation. Key equations: (1), (4), (6), (9), (10), (12), (13), (15)–(18), (27), (A1)–(A7). Table 1; Figures 1–4. | Core model, CF derivation, parameter effects, validation anchors |

### 2.2 Discussed but **not** reviewed in full (cited from general knowledge — ⚠ verify formulas against primaries before implementation)
| Source | Role in this spec |
|---|---|
| Albrecher, Mayer, Schoutens, Tistaert (2007), "The Little Heston Trap," *Wilmott* | Stable CF formulation (§3.3). **Verify the exact stable form against this paper.** |
| Gatheral (2006), *The Volatility Surface* | Stable CF convention; short-maturity ATM skew ≈ ρσ/(4√v̄) |
| Carr & Madan (1999), FFT pricing; Fang & Oosterlee (2008), COS method | Optional bulk-pricing alternatives (Phase 3+ only) |
| Andersen (2008), QE scheme; full-truncation Euler literature | Heston Monte Carlo under Feller violation |
| Cox, Ingersoll, Ross (1985) | Square-root process properties; Feller condition |
| Breeden & Litzenberger (1978) | q-density = e^{rτ} ∂²C/∂K² |
| Harrison & Kreps (1979); Harrison & Pliska (1981) | FTAP I/II (conceptual grounding only) |
| CBOE VIX white paper (methodology) | Discrete model-free implied variance formula (§3.6). **Verify coefficients.** |
| Carr & Wu (2009), "Variance Risk Premiums"; Bollerslev, Tauchen, Zhou (2009) | VRP definition/measurement conventions |
| van Binsbergen, Diamond, Grotteria (≈2019–2022), "Risk-Free Interest Rates" (box-spread rates) | Empirical basis: box rates persistently above Treasury yields (convenience yield). **Verify magnitudes before quoting in reports.** |
| Bates (1996); Dupire (1994); Hagan et al. (2002) SABR; Gatheral-Jaisson-Rosenbaum (2014/2018) rough vol | Model-selection context only; out of scope for implementation here |
| Ross (2015) recovery theorem + Borovička-Hansen-Scheinkman critique; Meucci "P vs Q" | Conceptual framing only |

### 2.3 Established findings vs. our interpretations/extensions
- **Established (from Heston 1993 directly):** everything in §3.1–§3.2, §3.4–§3.5; the qualitative parameter effects (ρ→skew, σ→kurtosis; ATM near-invariance given matched total variance); Eq. 27 transforms.
- **Established (broader literature, unreviewed here — verify):** little-trap instability and its fix; Feller-violating equity calibrations being routine; VRP positivity on average for equity indexes; box rates above Treasuries.
- **Our interpretations / proposed extensions (not literature-validated):** the four-way-vega exposure decomposition as a desk workflow; the recalibration (market-moved vs. calibration-moved) attribution algorithm (§6.A6); the measure-provenance labeling rule; the box-rate source waterfall with staleness decay (§6.A8); the "theo-curve deviation decomposition" reporting categories. Treat these as design proposals requiring validation, not established methodology.

---

## 3. Mathematical Framework

**Global notation.** S spot; v instantaneous variance (annualized, so v = 0.01 ⇔ 10% vol); x = ln S; K strike; T expiry; τ = T − t (year fraction; convention proposed ACT/365 — see §7); r continuously compounded risk-free rate; q continuous dividend/carry yield (generalized carry b where applicable — the existing library treats carry as first-class; Heston (1993) sets q = 0 and the equations below follow the paper, with the q-extension flagged in §7); z₁, z₂ standard Brownian motions with corr(dz₁, dz₂) = ρ; i the imaginary unit; φ the Fourier/CF argument.

### 3.1 Dynamics (risk-neutral unless stated)
Spot — *paper Eq. (1)*:
```
dS(t) = μ S dt + √v(t) · S dz₁(t)
```
Variance — CIR square-root, *paper Eq. (4)*:
```
dv(t) = κ[θ − v(t)] dt + σ √v(t) dz₂(t)
```
- κ > 0 mean-reversion speed (1/years); θ > 0 long-run variance; σ > 0 vol-of-vol; ρ ∈ (−1, 1).
- **Feller condition:** 2κθ ≥ σ² ⇒ v stays strictly positive. **Do not enforce as a constraint** (routinely violated by market calibrations; pricing CF remains valid). Emit a diagnostic warning; Monte Carlo must use full-truncation Euler (existing) or QE (future).

Risk-neutral vs. physical parameters — *paper Eq. (27)*, with volatility risk premium λ(S,v,t) = λv:
```
κ* = κ + λ        θ* = κθ / (κ + λ)
```
Calibration to options identifies **only** (κ\*, θ\*, σ, ρ, v₀); λ is unidentifiable from option prices alone and must never appear as a fitted parameter. For equities λ < 0 empirically ⇒ κ\* < κ, θ\* > θ (Q prices vol spikes as larger and more persistent than P). The existing `dlab.measures` Eq.-27 transform utilities cover the (κ, θ, λ) ↔ (κ\*, θ\*) mapping.

### 3.2 Pricing PDE and solution form
Valuation PDE — *paper Eq. (6)* (any claim U(S, v, t); under Q the premium term is absorbed):
```
½ v S² U_SS + ρσv S U_Sv + ½ σ²v U_vv + r S U_S
  + { κ[θ − v] − λv } U_v − r U + U_t = 0
```
European call ansatz — *paper Eq. (10)*:
```
C(S, v, t) = S·P₁ − K·e^{−rτ}·P₂
```
P₂ = Q-probability the option expires ITM, Pr[x(T) ≥ ln K]; P₁ = the same probability under the stock-numeraire ("share") measure. Put via put-call parity: `Put = C − S·e^{−qτ} + K·e^{−rτ}` (with q = 0 in the paper's setting).

Coefficient table — *paper after Eq. (12)*, for j = 1, 2:
```
u₁ = +½    u₂ = −½    a = κ*θ*    b₁ = κ* − ρσ    b₂ = κ*
```
(Equivalently the paper's b₁ = κ + λ − ρσ, b₂ = κ + λ, rewritten in starred Q-parameters.)

### 3.3 Characteristic function — original and **stable** formulation
Both P_j have CFs of exponential-affine form — *paper Eqs. (16)–(17)*:
```
f_j(x, v, t; φ) = exp( C_j(τ; φ) + D_j(τ; φ)·v + iφx )
```
**Original (paper) form — DO NOT implement as the production path:**
```
d = sqrt( (ρσφi − b_j)² − σ²(2 u_j φ i − φ²) )
g = (b_j − ρσφi + d) / (b_j − ρσφi − d)
C = r φ i τ + (a/σ²) · [ (b_j − ρσφi + d) τ − 2 ln( (1 − g e^{dτ}) / (1 − g) ) ]
D = ((b_j − ρσφi + d)/σ²) · (1 − e^{dτ}) / (1 − g e^{dτ})
```
This form suffers complex-logarithm branch-cut discontinuities at long maturities ("the little Heston trap"), plus overflow risk in e^{dτ}.

**Stable (Albrecher/Gatheral) form — the production path.** Flip the sign role of d (equivalently use g₂ = 1/g) so the exponential decays:
```
d  = sqrt( (ρσφi − b_j)² − σ²(2 u_j φ i − φ²) )      # principal square root
g₂ = (b_j − ρσφi − d) / (b_j − ρσφi + d)
C  = r φ i τ + (a/σ²) · [ (b_j − ρσφi − d) τ − 2 ln( (1 − g₂ e^{−dτ}) / (1 − g₂) ) ]
D  = ((b_j − ρσφi − d)/σ²) · (1 − e^{−dτ}) / (1 − g₂ e^{−dτ})
```
⚠ This stable form is reproduced from memory of the secondary literature. **Acceptance requirement:** verify symbol-for-symbol against Albrecher et al. (2007) / Gatheral (2006) before relying on it, and add the long-maturity continuity test of §9. The existing `dlab` Heston pricer reportedly already uses a trap-free CF in Lewis single-integral form; if confirmed, implement the P₁/P₂ (paper-form) pricer as a **cross-validation path**, not a replacement.

### 3.4 Inversion and price assembly — *paper Eq. (18)*
```
P_j = ½ + (1/π) ∫₀^∞ Re[ e^{−iφ ln K} f_j(x, v, T; φ) / (iφ) ] dφ
```
- Integrand is smooth and decays rapidly; the φ→0 limit is finite (remove the apparent 1/φ singularity by starting quadrature at φ₀ > 0 with Gauss-Legendre, or by series expansion — never evaluate at φ = 0).
- **Strike caching (paper footnote 3):** f_j does not depend on K; evaluate f_j on the quadrature nodes once per (maturity, parameter set) and reuse across all strikes — only e^{−iφ ln K} changes. This is the key bulk-pricing optimization for full chains.

### 3.5 Parameter-effect results (validation targets, not implementation)
- ρ controls **skewness**: third cumulant of log returns carries factor ρσ; short-maturity ATM implied-vol slope ≈ ρσ/(4√v̄) (sign/convention per Gatheral — verify). ρ < 0 ⇒ fat left tail ⇒ low strikes rich (equity skew). ρ = 0 ⇒ zero skewness exactly.
- σ controls **kurtosis**: with ρ = 0 the return law is a mixture of normals over integrated variance (Hull-White mixing); excess kurtosis scales with var(integrated variance) ∝ σ². Wings rise, ATM slightly falls.
- ATM near-invariance: for matched total variance, Heston ≈ Black-Scholes at-the-money.
- Deterministic-vol degeneration (σ → 0): v(t) solves the ODE dv = κ\*(θ\* − v)dt, and the price equals Black-Scholes with total variance
```
v̄·τ   where   v̄ = θ* + (v₀ − θ*)·(1 − e^{−κ*τ}) / (κ*τ)
```
This identity is an exact unit test (§9).

### 3.6 Model-free implied variance and the VRP
Continuous form (log-contract): E^Q[variance over τ] is recoverable from an OTM option strip. Discrete (VIX-style) approximation:
```
σ²_MF(τ) = (2/τ) Σ_i (ΔK_i / K_i²) e^{rτ} Q(K_i)  −  (1/τ)·(F/K₀ − 1)²
```
where Q(K_i) is the OTM option mid at strike K_i (puts below forward F, calls above), K₀ the first strike ≤ F, ΔK_i the strike spacing. ⚠ Coefficients/wing handling must be verified against the CBOE methodology document. `dlab.measures` reportedly already implements MFIV — inventory first.
VRP per maturity:
```
VRP(τ) = σ²_MF(τ)  −  E^P[ RV(τ) ]
```
with E^P supplied by the external GARCH repo (interface in §5). Decomposition caveat to carry into reporting: an observed gap = true premium + model misspecification + estimation noise; the tail component is conditioned on disasters not in sample (peso problem).

### 3.7 Box-spread implied rates
European box at strikes K₁ < K₂, expiry T: long K₁ call, short K₂ call, short K₁ put, long K₂ put. Payoff ≡ D = K₂ − K₁ in every terminal state (style must be European — SPX/XSP class; American-style boxes carry early-exercise risk and are **out of scope**).
Implied continuously compounded rate from box package price B:
```
r_box = −ln(B / D) / τ
```
Money-market (simple, ACT/360) alternative: `r_simple = (D/B − 1) · (360/days)`. **Convention is a human-review decision (§7).**
Two-sided rates: buying the box = lending ⇒ lend rate from the offer-side package price; selling the box = borrowing ⇒ borrow rate from the bid side. Compute the package bid/offer from leg quotes conservatively (cross the spread on each leg for the executable side) **and** from native complex-order-book quotes when available (preferred — leg-combination overstates the true package spread).
Theo deviation: Δ(τ) = r_box(τ) − r_curve(τ) for each candidate curve (Treasury CMT, OIS, term SOFR). Expected sign: market above theo; expected tenor pattern: widening with τ (term-funding premium) — the engine must report Δ by tenor to test this.

### 3.8 Q-sensitivities and the exposure composition
Greek set for Heston positions: delta, gamma, theta, plus four-way vega — ∂V/∂v₀, ∂V/∂θ\*, ∂V/∂ρ, ∂V/∂σ — and ∂V/∂κ\*. All by central finite differences with **relative** bump sizes (per the repo's bug-catalog principle); analytic delta ∂C/∂S = P₁ (paper form) available as a cross-check.
Exposure pipeline: P&L(scenario) = Greeks (Q) applied to shock vectors drawn from P (historical episodes, GARCH paths). VaR = quantile of the P-shock distribution pushed through Q-valuations. Full revaluation (not Greek-linearized) must be available for large shocks.

---

## 4. Figures, Charts, and Graphics

All four figures and Table 1 come from Heston (1993) and are **replication targets** (Phase 4 deliverables). The paper's curves are read qualitatively; only the explicitly printed numbers below are observed values.

### 4.0 Table 1 — default simulation parameters (fully observed)
```
κ* = 2    θ* = 0.01    v(0) = 0.01    ρ = 0    σ = 0.1
τ = 0.5 years    r = 0    K = 100
```
Caption notes these roughly correspond to Knoch (1992) yen/DM currency-option estimates (κ chosen "more reasonable"); Knoch's thesis is unavailable — exact provenance not replicable.

### 4.1 Figure 1 — conditional density of 6-month log return vs. ρ ∈ {−0.5, 0, +0.5}
- Demonstrates: ρ > 0 ⇒ fat right/thin left tail; ρ < 0 mirror image; densities normalized to zero mean, unit variance.
- Reproduce: density by Fourier inversion of the return CF: p(x) = (1/π)∫₀^∞ Re[e^{−iφx} f(φ)] dφ, on a grid of x ∈ [−0.3, 0.3] (f here = CF of the log-return under the pricing dynamics, Table 1 parameters, overriding ρ). Standardize using mean/variance from CF derivatives at φ = 0 (numerical differentiation acceptable).
- Inputs: Table 1 only. No additional data needed.

### 4.2 Figure 2 — Heston minus vol-matched Black-Scholes price vs. spot, ρ = ±0.5
- Demonstrates: ρ = +0.5 raises OTM-call/lowers ITM-call prices vs. BS; ρ = −0.5 the mirror; crossing near ATM; peak magnitudes ≈ ±$0.10 (approximate, read from axis).
- Observed anchors (printed in caption): for ρ = −0.5 and ρ = +0.5 respectively, matched BS vols **7.10%** and **7.04%**; ATM option values **$2.83** and **$2.81**.
- Reproduce: for spot grid ≈ [70, 140], price Heston call (Table 1 + ρ override); compute the model's total return variance over τ from the CF (second cumulant); price BS with that matched vol; plot the difference. Matching convention: equalize variance of the spot return over the option's life (paper footnote 6 — determined from the CF).

### 4.3 Figure 3 — density vs. σ ∈ {0, 0.2, 0.4}
- Demonstrates: σ fattens both tails symmetrically (kurtosis), peak rises; σ = 0 is exactly normal.
- Reproduce: as Fig. 1 with σ overrides, ρ = 0.

### 4.4 Figure 4 — price difference vs. BS for σ ∈ {0.1, 0.2}
- Demonstrates: wings up, near-the-money down; little skew effect.
- Observed anchors (caption): both curves share BS vol **7.07%**; ATM option value printed as **"12.82"** — ⚠ **likely an OCR/typesetting artifact** (inconsistent with Fig. 2's ≈ $2.8 ATM values under near-identical parameters; $2.82 is plausible). Treat as approximate; verify against a clean copy of the paper before using as a hard test value.
- Reproduce: as Fig. 2 with σ overrides, ρ = 0.

### 4.5 Graphics not replicable / not reviewed
- The paper's hand-drawn curve shapes beyond printed anchors: validate qualitatively (sign patterns, crossing locations, monotonicities), not point-by-point.
- `greek_attribution_template.png` exists in the project workspace but **was not reviewed in this conversation**; potentially relevant to Phase 3/4 reporting layout. Flag for human direction before use.
- No box-spread or VRP charts were produced in the conversation; §8 Phase 4 proposes them (deviation-by-tenor; VRP time series) as new artifacts, not replications.

---

## 5. Proposed Python Architecture

Extend the existing `src/dlab/` layout (do not restructure what exists; follow the repo's one-pricing-contract principle: `price(option, mkt, **model_params) -> PricingResult`, vectorized, generalized carry, deterministic seeding, numpy/scipy only in model code).

```
src/dlab/
├── core/                      # EXISTS — instruments, market, result objects (inventory, reuse)
├── models/
│   └── heston.py              # EXISTS — Lewis single-integral CF pricer + full-truncation Euler MC
│                              # ADD: paper-form P1/P2 pricer (cross-validation), analytic delta = P1,
│                              #      CF-node caching across strikes, CF moment utilities (mean/var of return)
├── vol/
│   ├── implied.py             # EXISTS — robust implied vol
│   └── surface.py             # NEW — chain → cleaned quote set → IV surface container
│                              #       (forward inference, OTM selection, arb filters)
├── calibration/
│   ├── least_squares.py       # EXISTS (harness) — extend
│   └── heston_fit.py          # NEW — 5-param calibration: bounds, multi-start, IV-space objective,
│                              #       vega weights, identifiability diagnostics, Feller warning
├── greeks/
│   └── engine.py              # NEW — bump-and-revalue GreekVector incl. 4-way vega + dκ*;
│                              #       relative bumps; recalibration decomposition (§6.A6)
├── measures/                  # EXISTS (B-L density, MFIV, VRP, Eq.27 transforms) — extend:
│   ├── mfiv.py                #       strike-truncation diagnostics, per-maturity term structure
│   ├── vrp.py                 #       VRP = MFIV − P-forecast; provenance tags; persistence adapter
│   └── forecasts.py           # NEW — PForecastProvider protocol (GARCH repo adapter; see interface below)
├── rates/
│   ├── curves.py              # NEW — DiscountCurve abstraction (flat r, pillar curve w/ interpolation;
│   │                          #       loaders for Treasury/OIS/SOFR marks at the application layer)
│   └── box_spreads.py         # NEW — leg→package assembly, implied-rate math, source waterfall,
│                              #       QC filters, two-sided rate curve, theo-deviation report
├── pipeline/
│   └── exposure.py            # NEW (Phase 3) — Q-sensitivities × P-scenarios composition;
│                              #       scenario containers; full-reval fallback
└── tests/                     # mirror every new module; golden values from §9
```

**Key interfaces (schemas, not code):**
- `HestonParams`: frozen dataclass `(kappa, theta, sigma, rho, v0)` — **all Q-starred by convention**; `.feller_ok` property; validation (positivity, |ρ| < 1).
- `PForecastProvider` (protocol): `expected_realized_variance(asof: date, horizon_days: int) -> float` (+ optional distribution). The GARCH repo plugs in behind this; **its concrete API is unresolved (§7)** — build to the protocol with a CSV/SQL-backed stub.
- `BoxQuote`: `(expiry, k1, k2, side, package_price, source, timestamp, firmness)` where `source ∈ {quoted_spread_book, complex_order_book, box_index, dealer_run}` and `firmness ∈ {firm, last_sale, indicative}`.
- `BoxRatePoint`: `(tenor, rate_bid, rate_mid, rate_ask, convention, sources_used, staleness_s, qc_flags)`.
- Persistence (application layer, SQL — tables proposed, names to human review): `calib_params` (timestamped parameter sets + fit diagnostics), `vrp_series` (asof, tenor, mfiv, p_forecast, vrp, provider), `box_rates` (BoxRatePoint fields + theo deviations per curve). **Every stored vol/variance/rate row carries a `measure` tag ∈ {Q_implied, P_forecast, traded} — the provenance rule is a hard requirement.**
- Dependencies: `numpy`, `scipy` (core), `pytest` (tests), `pandas`/`Flask`/DB driver at the application layer only. No QuantLib dependency; QuantLib permitted as a *dev-only, optional* benchmark (human review §7).

---

## 6. Implementation Logic

### A1 — Stable Heston CF evaluation
- **Inputs:** HestonParams, x = ln S (or ln F with carry handled consistently), r, τ, node array φ (shape (N,)), j ∈ {1, 2}.
- **Process:** compute b_j, u_j per §3.2; d via principal complex sqrt; g₂, C, D per §3.3 stable form; return exp(C + D·v₀ + iφx) as complex array. Guard: when |1 − g₂| or |1 − g₂e^{−dτ}| underflow, fall back to series/limit handling; document the σ → 0 and φ → 0 limits.
- **Outputs:** f_j(φ) complex array.
- **Edge/stability:** never form e^{+dτ}; keep the log argument away from the negative real axis (the stable form's purpose — verify with the §9 continuity test); complex dtype complex128 throughout.
- **Validation:** f₂(φ=0) = 1 exactly; CF moments at φ = 0 match the deterministic-path mean/variance when σ = 0.

### A2 — European pricing via P₁/P₂ inversion
- **Inputs:** chain of strikes K (vectorized), common (S, r, τ, params).
- **Process:** fixed Gauss-Legendre rule on φ ∈ (0, φ_max] (proposed default N = 128 nodes, φ_max ≈ 200 with an adaptive check that the integrand tail < tol — defaults to be tuned in Phase 1 and recorded); evaluate f₁, f₂ **once** on nodes; for each K apply e^{−iφ ln K}/(iφ), integrate, assemble P_j; price = S·P₁ − K·e^{−rτ}·P₂; puts via parity.
- **Outputs:** PricingResult per repo contract (price, optional Greeks, diagnostics incl. integration-tail estimate).
- **Performance:** O(N_nodes) CF cost shared across all strikes per maturity; strike loop fully vectorized (outer product over nodes × strikes).
- **Validation:** parity; monotonicity in K; cross-check vs. the existing Lewis-form pricer to ~1e-8; BS degeneration (§3.5).

### A3 — Surface construction & IV
- Clean chain (drop crossed/zero quotes), infer forward per expiry (put-call parity regression at ATM strikes), select OTM side, invert IV with the existing solver, store (expiry, k = ln(K/F), iv, weight). Weighting default: vega weights (proposed).

### A4 — Calibration (Phase 2 core)
- **Inputs:** IV surface (one or more expiries), initial guesses, bounds: κ\* ∈ [0.01, 20], θ\* ∈ [1e-4, 1], σ ∈ [0.01, 3], ρ ∈ [−0.999, 0.999], v₀ ∈ [1e-4, 1].
- **Process:** `scipy.optimize.least_squares` on IV residuals (model IV via pricing + inversion — cache CF per candidate), multi-start (≥ 5 dispersed starts; identifiability map seeds them: ρ from observed skew slope sign, v₀ from short-dated ATM IV², θ\* from long-dated ATM IV², σ from wing curvature), soft-L1 loss optional. Feller violation ⇒ warning in diagnostics, never a constraint. Per-expiry fits and joint-surface fit both supported; **calibration target scope (slices vs. full surface) is a standing design question — implement both, default joint.**
- **Outputs:** HestonParams + fit report (RMSE in vol points, per-point residuals, Jacobian condition number, parameter standard errors, Feller flag), persisted with timestamp + market-snapshot id.
- **Validation:** round-trip test (synthesize surface from known params + noise ⇒ recover within tolerance); residuals should not exhibit maturity-structured bias on synthetic data.

### A5 — Greeks engine
- Central differences with relative bumps (proposed: ΔS = 1e-4·S, Δv₀ = 1e-4 absolute floor 1e-6, Δθ\* likewise, Δρ = 1e-3, Δσ = 1e-3, Δκ\* = 1e-3 — tune and freeze in Phase 2); analytic delta = P₁ as cross-check; theta via τ bump with sign convention documented at the API boundary (repo convention).
- Dollarization (contract multiplier, position size) stays at the application layer.

### A6 — Recalibration decomposition (proposed methodology — requires validation)
Day-over-day Greek change conflates market moves and calibration moves. Attribution (market-first convention):
```
ΔG_total = G(mkt₁, θ₁) − G(mkt₀, θ₀)
         = [G(mkt₁, θ₀) − G(mkt₀, θ₀)]   # market-moved (params frozen)
         + [G(mkt₁, θ₁) − G(mkt₁, θ₀)]   # calibration-moved
```
Report both components per Greek per position. **Known limitation:** attribution is order-dependent (path dependence); the market-first convention is a design choice — document it and optionally report the reverse-order bound.

### A7 — MFIV and VRP monitor
- MFIV per §3.6 on the cleaned OTM strip; diagnostics: strike-range coverage (min/max k), truncation-error estimate (wing extrapolation on/off as a flag), ΔK handling at boundaries. Reconcile against the existing `dlab.measures` implementation; unify to one code path.
- VRP(τ) = MFIV(τ) − PForecastProvider.expected_realized_variance(asof, τ); persist with provenance tags and the provider id. Nightly batch entry point (application layer) writing to `vrp_series`.
- **Validation:** flat-BS synthetic surface ⇒ MFIV = σ²_BS to discretization tolerance; VIX replication from a published CBOE strip is the gold benchmark (**requires strip data — unresolved**).

### A8 — Box-spread rate engine
1. **Assemble package quotes.** Prefer native complex-order-book package quotes; else combine legs (executable side = cross each leg's spread; mid side = leg mids). Record source + firmness + timestamp per BoxQuote.
2. **QC filters:** reject crossed packages (bid > ask), negative or ≥ D prices, stale beyond cutoff, boxes violating B ≤ D·e^{−r_min τ} sanity bounds; flag wide markets (spread > threshold in rate terms).
3. **Implied rates:** per §3.7 under the configured convention; compute per side (borrow from bid, lend from offer) and mid.
4. **Waterfall per tenor:** firm current quotes → last sales with staleness decay weight w = 2^{−Δt/half_life} (half-life a config parameter — proposed 30 min intraday; unresolved) → published box index level → dealer-run indicatives. Output the blended BoxRatePoint with `sources_used` recording the provenance; never silently mix tiers — blend only within a tier, fall through between tiers.
5. **Theo deviation report:** Δ(τ) vs. each configured DiscountCurve; tabulate by tenor; persist. Narrative decomposition categories (convenience yield / term premium / balance-sheet / segmentation / plumbing) are **reporting labels, not model outputs** — the engine measures only total Δ(τ); do not implement a numerical split without further research.
- **Validation:** synthetic round-trip (price a box off a known flat curve ⇒ recover the rate to machine precision); long-box vs. short-box rate ordering (borrow ≥ lend); European-style guard (reject American-style underlyings).

### A9 — Figure replication (Phase 4)
Density inversion + vol-matched BS comparisons per §4; emit matplotlib figures and a parameter-anchored assertion set (Fig. 2 caption values within tolerance; Fig. 4 anchor subject to the OCR caveat).

---

## 7. Assumptions and Open Questions

### Confirmed (established in the conversation / sources)
1. Production CF path must be the stable (trap-free) formulation; original paper form only as a documented reference/cross-check.
2. Calibrated parameters are Q-objects; exactly five fitted parameters (κ\*, θ\*, σ, ρ, v₀); λ never fitted.
3. Feller condition: warn, never constrain; MC schemes must tolerate violation.
4. CF cached across strikes per maturity (paper footnote 3) — required, not optional.
5. European vanillas only for the Heston closed form; American handling stays with the existing tree/FDM/approximation models.
6. Architectural separation of Q (pricing/Greeks) from P (forecasts/scenarios); composition only in the exposure pipeline; **measure-provenance tag on every persisted number.**
7. Box engine: European-style boxes only; market sources are authoritative; model's role is interpolation/QC, not rate generation; rates are two-sided.
8. Recalibration conflation must be surfaced (A6), not hidden.
9. Repo conventions: one pricing contract, vectorized, numpy/scipy-only model layer, `python -m pytest`, no restructuring of existing modules without sign-off.

### Proposed (reasonable defaults requiring validation/tuning)
1. Gauss-Legendre N = 128, φ_max ≈ 200 with tail check (tune in Phase 1; freeze as defaults).
2. Vega-weighted IV-space calibration objective; joint-surface default with per-slice option; multi-start count ≥ 5.
3. Bump sizes in A5; market-first attribution order in A6.
4. Day-count ACT/365 for τ; continuous compounding internally for all rates (box output convertible to money-market convention for display).
5. Staleness half-life 30 min for box last-sales; tiered (non-mixing) waterfall.
6. SQL table names/shapes in §5; nightly batch cadence for the VRP monitor.
7. MFIV wing handling: no extrapolation by default, truncation diagnostics always reported.

### Unresolved (could materially change the implementation — do not invent)
1. **GARCH repo API** for `PForecastProvider` (function signatures, horizon conventions, variance vs. vol units, data location). Build to the protocol; integration blocked until specified.
2. **Box-market data access:** vendor/feed formats, entitlement, and field layouts for the quoted spread book, complex order book, published box index levels, and dealer runs. The engine must be built against the `BoxQuote` schema with file/SQL loaders; live adapters blocked until specified.
3. **Dividend/carry treatment for Heston:** paper sets q = 0; the funds trade options on a dividend-paying ETF underlying. Decide: continuous-yield q extension of the CF (standard: replace r in the x-drift with r − q and discount legs appropriately) vs. forward-based formulation. **Must be resolved before calibrating to real chains.** ⚠ The q-extended CF form was not derived in the conversation — verify against a standard reference before implementing.
4. **Rate convention for published box rates** (continuous vs. ACT/360 simple) — stakeholder/display decision.
5. **Underlying scope for calibration/VRP** (index options vs. the funds' FLEX complex) and quote snap times.
6. Whether QuantLib may be used as a dev-only benchmark dependency.
7. Exact current contents of the existing `heston.py`, `measures/` modules (inventory step 0 resolves this).
8. Fig. 4 ATM anchor ("12.82") pending verification against a clean copy of the paper.
9. `greek_attribution_template.png` purpose and whether Phase 3/4 reporting should conform to it.

---

## 8. Implementation Priorities

**Phase 1 — Minimal working core (extend/verify existing).**
Deliverables: repository inventory report; stable-CF P₁/P₂ pricer with strike caching; CF moment utilities; cross-validation harness vs. the existing Lewis pricer; σ→0 BS-degeneration and parity tests green.
Acceptance: all §9 group-1 tests pass; two independent CF paths agree ≤ 1e-8 on a strike×maturity lattice including τ = 10y (trap test); no regression in the existing 43-test suite.

**Phase 2 — Calibration + Greeks + validation.**
Deliverables: surface builder; `heston_fit` with diagnostics; Greeks engine incl. four-way vega and A6 attribution; synthetic round-trip calibration suite; parameter-persistence schema draft for human review.
Acceptance: synthetic recovery within tolerance (e.g., ρ ± 0.05, v₀/θ\* ± 10% rel under realistic noise — tune and freeze); attribution components sum exactly to ΔG_total; documented bump defaults.

**Phase 3 — Measures productionization + box engine + exposure pipeline.**
Deliverables: unified MFIV path with diagnostics; VRP monitor batch + persistence with provenance tags; `PForecastProvider` stub + adapter slot; box engine (assembly, QC, rates, waterfall, deviation report) against file-based fixtures; exposure composition (Q-Greeks × P-scenarios, full-reval fallback).
Acceptance: MFIV flat-surface identity; box synthetic round-trips; waterfall provenance recorded on every output row; end-to-end scenario P&L on a toy book matches full revaluation within linearization-documented error.

**Phase 4 — Research replication, visualization, reporting.**
Deliverables: Figures 1–4 replication scripts/notebook with anchored assertions; VRP time-series and box-deviation-by-tenor report templates; reference-doc cross-links and CHANGELOG entries in the living markdown files.
Acceptance: Fig. 2 caption anchors reproduced within stated tolerance; qualitative shape checks for all four figures; reports render from persisted tables without touching model code.

---

## 9. Verification and Testing

**Group 1 — identities & limits (unit tests):**
- f₂(φ=0⁺ limit) → 1; put-call parity to 1e-10 across a strike×maturity×parameter lattice.
- σ→0 degeneration: Heston price = BS(total variance v̄τ) with v̄ from §3.5, to 1e-8.
- ρ = 0 ⇒ zero return skewness (third cumulant from CF derivatives ≈ 0).
- Monotonicity: price nonincreasing in K (calls); nondecreasing in v₀ and θ\*.
- Little-trap continuity: price as a function of τ on [0.1, 15]y is smooth (no jumps > numerical tolerance between adjacent τ grid points) for stressing parameter sets (high σ, large |ρ|, long τ).
- Feller-violating parameter sets price without NaN/Inf and emit the warning.

**Group 2 — cross-model (integration tests):**
- Paper-form P₁/P₂ pricer vs. existing Lewis single-integral pricer ≤ 1e-8.
- Heston CF vs. existing Heston Monte Carlo within 3·SE (repo already encodes this pattern — extend to new code path).
- Analytic delta (P₁) vs. bump delta.

**Group 3 — research-anchored (golden values):**
- Table 1 parameter set prices stored as goldens after Phase-1 cross-validation (self-consistency protection).
- Fig. 2 caption anchors: BS-matched vols 7.10%/7.04%; ATM values $2.83/$2.81 (tolerance to be set after first replication; the paper prints 2 decimals).
- Fig. 4 anchor only after resolving the OCR caveat.

**Group 4 — measures & rates:**
- MFIV on synthetic flat-BS surface = σ²_BS within discretization tolerance; tolerance shrinks as strike grid refines (convergence test).
- VIX replication from a published CBOE strip (blocked on data — mark xfail-with-reason until available).
- Box: synthetic round-trip to machine precision; borrow ≥ lend; QC rejections (crossed, stale, bound-violating) each covered; waterfall tier non-mixing property.
- Provenance: persistence-layer test asserting no row written without a measure tag.

**Known-impossible exact replications:** Knoch (1992) parameter provenance; the paper's hand-drawn curve coordinates beyond printed anchors; historical market datasets for VRP/box backfills (depends on data access, §7); any numerical split of the box-deviation into its economic components (reporting labels only).

---

## 10. Coding Agent Handoff — Checklist

**Step 0 (blocking): repository inventory.** Enumerate existing modules/tests touching Heston, implied vol, measures, calibration harness; produce a gap report against this spec; confirm which items of §5 already exist. Do not write new model code before this report exists.

**Execution order:**
1. Step 0 inventory → human review of gap report.
2. Phase 1 (stable CF cross-path, caching, moments, tests) — pure extension, low risk.
3. Resolve §7-Unresolved #3 (carry/q) with the human → then Phase 2 calibration on real chains.
4. Phase 2 Greeks + attribution.
5. Phase 3 measures/VRP (stub provider) and box engine (file fixtures) in parallel — they are independent.
6. Phase 3 exposure composition.
7. Phase 4 replication + reporting.

**Critical dependencies:** numpy, scipy, pytest (present); fixture data for box quotes (create synthetic fixtures immediately; live adapters blocked per §7); GARCH provider spec (stub until provided); clean Heston (1993) copy for the Fig. 4 anchor.

**Major technical risks:**
- CF branch-cut handling if the stable form is transcribed incorrectly — mitigated by the τ-continuity test and the two-path cross-check (highest-priority tests).
- Calibration non-convexity → multi-start + identifiability-seeded guesses; report Jacobian conditioning.
- Silent unit errors (variance vs. vol, annualization, day-count) — mitigated by the provenance tag + unit-labeled dataclass fields + §9 identities.
- Quadrature mis-tuning (φ_max/N) at extreme parameters — diagnostics must report tail mass; adaptive fallback.
- Leg-combined box spreads overstating package spreads — prefer native package quotes; label which assembly produced each rate.

**Decisions requiring human review before the relevant phase:** carry/q extension form (before Phase-2 real-chain calibration); rate convention and SQL schema names (before Phase-3 persistence); staleness half-life and waterfall thresholds (before box engine go-live); QuantLib-as-dev-benchmark; calibration scope default (joint vs. slices) if results diverge materially; use of `greek_attribution_template.png`.

**Definition of completion:** all §9 groups 1–2 green plus group 3 goldens locked; Phase-2 synthetic calibration recovery criteria met and frozen in tests; Phase-3 engines run end-to-end on fixtures with provenance-tagged persistence; Phase-4 Figures 1–4 replicated with anchored assertions and the replication notebook committed; existing test suite unbroken; every substantive change logged in the living reference files' CHANGELOGs; a final summary mapping each spec section to the modules/tests that implement it.

---

*End of specification.*
