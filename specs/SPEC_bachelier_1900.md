# SPEC_bachelier_1900.md — Technical Implementation Specification

**Target:** `derivatives-lab` (package `dlab`), Python 3.11+
**Status:** DRAFT — pending human sign-off on open design decisions (§7 Unresolved, §10.4)
**Companion reference:** `quant_foundations_reference.md`, Paper 1 (Bachelier 1900) — equation
labels B1–B14 used below match that document; this spec restates every equation in full and
is self-contained without it.

| Version | Date | Change |
|---|---|---|
| 0.1 | 2026-11-22 | Initial draft from Bachelier (1900) research conversation |

---

## 1. Project Objective

### 1.1 Problem being solved

Implement the **Bachelier (normal / arithmetic Brownian) option model** as a first-class
pricing model in `dlab`, together with the paper-specific machinery that makes Bachelier
(1900) uniquely valuable: first-passage (barrier-touch) analytics, the 1900 "prime" option
contract system, take-profit strategy valuation via absorbed densities, and a full
replication of the paper's empirical calibration on the 3% French Rente (1894–1898).

This is the historical and mathematical foundation layer of the dlab reference-architecture
sequence (Bachelier → Black-Scholes → Merton → Heston → SABR → rough vol). It also has
direct desk utility.

### 1.2 Underlying theory (summary)

Bachelier models the deviation of a price from its carry-adjusted forward ("true price") as
driftless arithmetic Brownian motion:

    S_T = F + sigma_N * W_T        X := S_T − F ~ N(0, sigma_N^2 * T)

Pricing is by the **fair-game axiom**: the expected P&L of any speculation, measured
relative to the forward, is zero (a martingale assumption — economically, pricing under the
forward measure, asserted rather than derived from replication). From this follow:

- A Gaussian transition density satisfying the Chapman-Kolmogorov convolution equation and
  the heat equation ("radiation of probability").
- Closed-form option values; ATM value = sigma_N * sqrt(T / 2π) (the √t law).
- Density = second strike-derivative of option value (Breeden-Litzenberger, 78 years early).
- Reflection-principle first-passage results: P(touch by T) = 2 · P(beyond at T); Lévy
  first-passage density (infinite mean); method-of-images absorbed density.

### 1.3 What the Python implementation should accomplish

1. A vectorized Bachelier pricer conforming to dlab's **one pricing contract**
   (`price(option, mkt, **model_params) -> PricingResult`), with full analytic Greeks and
   normal-implied-vol inversion, usable by the Phase-3 exposure engine alongside the
   existing Black-Scholes, binomial, MC, FD, Merton, and Heston models.
2. First-passage / barrier-touch analytics (touch probabilities, first-passage density and
   moments, absorbed densities, take-profit strategy expectation).
3. The 1900 contract set as objects: primes (fixed premium, solved spread), simple options,
   put-and-call (straddle), calls-of-more of order n — each with payoff, fair value,
   success probability, and payoff-diagram data.
4. A replication module that reproduces the paper's calibration (b = 0.264 centimes/day,
   k = 5 centimes/√day) and every verifiable numeric claim (see §9.6 targets).
5. Cross-validation against existing dlab components: put-call parity harness,
   Breeden-Litzenberger identity against `dlab.measures`, MC path validation, and the
   Bachelier↔Black-Scholes near-ATM vol translation sigma_N ≈ S · sigma_LN.

### 1.4 Users, inputs, outputs

- **Users:** the desk/dlab maintainer and downstream dlab phases (calibration, exposure
  engine, stat-arb). Stat-arb relevance is first-class: pairs spreads and eigenportfolio
  residuals are arithmetic objects that cross zero, for which lognormal models are
  ill-posed and Bachelier is the natural model.
- **Inputs:** forward (or spot + carry), normal vol sigma_N (price units / √time), time to
  expiry, strike(s); for replication, the paper's constants in paper units.
- **Outputs:** `PricingResult` (price, GreekVector, diagnostics), probability objects
  (touch, exercise, profit), densities on grids, replication tables, payoff-diagram arrays.

---

## 2. Research and Source Material

### 2.1 Fully reviewed in this project

- **L. Bachelier, "Théorie de la Spéculation," Annales scientifiques de l'École Normale
  Supérieure, Sér. 3, 17 (1900), pp. 21–86.** English translation by D. May ("The Theory
  of Speculation"). PDF reviewed in full; summarized in
  `quant_foundations_reference.md` §1.0–§1.9.
  - **Source-file caveat (material):** the translation's numerals are typeset in a font
    that defeats text extraction — most numbers in the PDF's text layer extract as blanks.
    Pages 27–28 were re-read as rasterized images to recover the calibration constants and
    several empirical checks. All other numeric values used here are either (a) re-derived
    from the model independently, or (b) taken from Bachelier's prose ("two chances in
    three"). Any further table value must be re-read from the PDF as an image before use.
  - **Known transcription discrepancy to re-verify:** the 10-day entry of the a = 5√t
    table was transcribed as 16.13, but the formula gives 5·√10 = 15.811. The formula
    value governs; treat 16.13 as a probable misread of the rasterized digits.
  - Translator-flagged errata in the original (pp. 44–45): two constants in the
    most-probable-price section; use the translator's corrections.

### 2.2 Referenced but NOT reviewed in this conversation (do not treat contents as verified here)

Discussed only at the level of lineage/claims; several have their own dlab reference files
from prior work (noted), but none were re-read in this conversation:

- Samuelson (1965), rational warrant pricing / GBM — repairs additive prices.
- Black & Scholes (1973); Merton (1973) — replication-based pricing, discounting.
  (dlab has `merton_1973_reference.md` and a drafted `SPEC_black_scholes_1973.md`.)
- Merton (1976) jump-diffusion — repairs continuity.
- Breeden & Litzenberger (1978) — density from strike curvature (already implemented in
  `dlab.measures`).
- Mandelbrot (1963) — stable laws, fat tails (attacks finite variance).
- Heston (1993), Hagan et al. SABR (2002), Dupire (1994), Gatheral-Jaisson-Rosenbaum rough
  vol (2014) — stochastic/local/rough vol (dlab reference files exist for Heston, SABR,
  rough vol).
- Engle (1982) / Bollerslev (1986) ARCH/GARCH — P-measure volatility dynamics.
- CME's April 2020 switch of negative-price energy options to the Bachelier model —
  cited from general knowledge; verify the CME advisory notice if it is to be quoted.
- D. André's ballot-problem result (reflection principle) — as cited inside Bachelier.

### 2.3 Established findings vs. our interpretations

**Established (in the paper):** B1–B14 equations below; the √t law; 0.345 ATM-buyer
probability; reflection principle; images density; calibration b = 0.264, k = 5.

**Our interpretations / extensions (proposed, not in the paper):**
- The notation bridge sigma_N = k·√(2π) and all modern-form restatements.
- The observation that Bachelier implicitly sets P = Q (same k calibrated historically and
  used for pricing; no variance risk premium) — framing, for the dlab P-vs-Q seam.
- The "seven assumptions → successor map" (each later model repairs one assumption).
- The identification h = E[(X − m)⁺] (premium equals a normal call struck at the foot) —
  algebraically exact, derived by us from his pricing equation.
- The closed form for "effective expectation" E⁺ = 2c(1−Φ(2u)) + sigma_T(φ(0)−φ(2u)) —
  derived by us; shown algebraically identical to Bachelier's printed form (§3.9). Must be
  re-verified symbolically and numerically in tests.
- sigma_N ≈ S·sigma_LN near-ATM translation; 0.8·sigma·√t straddle rule.
- Discounting and generalized-carry extensions (§3.10) — modern additions, absent in 1900.

---

## 3. Mathematical Framework

### 3.0 Conventions, units, and sign conventions (read first — classic bug source)

- **Primary parametrization (modern units):** forward F, strike K, normal volatility
  sigma_N in price units per √year, time T in years. Deviation X := S_T − F; relative
  strike m := K − F (so m < 0 is ITM for a call). Moneyness
  d := (F − K) / (sigma_N·√T) = −m / (sigma_N·√T).
  Φ, φ = standard normal CDF, PDF. sigma_T := sigma_N·√T (terminal std dev).
- **Paper units (replication module only):** time in days, prices in centimes;
  Bachelier's coefficient of instability k relates by
  **sigma_N = k·√(2π)**, k = sigma_N/√(2π) ≈ 0.3989·sigma_N. His a := k·√t is the ATM
  call value. Trading-day convention in the paper: 365 calendar / 307 trading days; a
  single trading day uses t = 365/307 (a₁ = 5.45, b₁ = (365/307)·b = 0.313).
- **No discounting in the paper.** All 1900 formulas are undiscounted expectations.
  Modern discounted variants are a flagged extension (§3.10), not a silent default.
- Negative F and negative K are **valid inputs** (spreads, rates); no positivity guards
  that would reject them.

### 3.1 (B1) Fair-game / martingale axiom

    E[ S_T − F ] = 0    relative to the true (forward) price; holds for stopped strategies.

Computational role: sets drift = 0 in all pricing; drift enters only through carry (§3.10)
or the paper's b coefficient (§3.11).

### 3.2 (B2, B3, B5) Process, density, PDE

    Chapman-Kolmogorov:  p(z, t1+t2) = ∫ p(x, t1) · p(z−x, t2) dx
    Density:             p(x, T) = (1 / (sigma_N·√(2πT))) · exp(−x² / (2·sigma_N²·T))
    Bachelier form:      p(x, t) = (1 / (2π·k·√t)) · exp(−x² / (4π·k²·t))
    Forward PDE:         ∂p/∂T = (sigma_N²/2) · ∂²p/∂x²

Note (for docs/tests, not code): B2 is also solved by non-Gaussian stable laws; the
Gaussian requires the additional finite-variance assumption.

### 3.3 (B6) Vanilla pricing (undiscounted Bachelier)

    Call:  C(F, K, sigma_N, T) = (F − K)·Φ(d) + sigma_N·√T·φ(d),   d = (F−K)/(sigma_N·√T)
    Put:   P = (K − F)·Φ(−d) + sigma_N·√T·φ(d)
    Parity (undiscounted):  C − P = F − K

Limits / edge cases: T→0 or sigma→0 ⇒ C → max(F−K, 0) (implement as the limit, no 0/0);
deep OTM: compute in a numerically stable way (scipy.special.ndtr; consider log-space /
erfcx for |d| large).

### 3.4 Greeks (analytic, undiscounted)

    Delta_call = Φ(d)          Delta_put = Φ(d) − 1        (Delta_call − Delta_put = 1)
    Gamma      = φ(d) / (sigma_N·√T)
    Vega       = √T · φ(d)
    Theta_call = − sigma_N · φ(d) / (2·√T)      (calendar-time derivative of value; sign
                                                 convention at the API boundary per DESIGN)
    Dual delta (∂C/∂K) = −Φ(d)

### 3.5 (B7) Strike-space identities (Breeden-Litzenberger)

    ∂C/∂K  = −Φ(d) = −P(S_T > K)         ∂²C/∂K² = φ(d)/(sigma_N·√T) = p(K−F, T) = Gamma

Exact identity in this model: risk-neutral density equals Gamma. Serves as an analytic
test target for the existing numerical B-L differentiator in `dlab.measures`.

### 3.6 (B8, B9) ATM results and time-invariant probabilities

    a := C_ATM = sigma_N·√(T/2π) ≈ 0.398942·sigma_N·√T        (Bachelier: a = k·√t)
    Straddle_ATM = 2a ≈ 0.797885·sigma_N·√T                    (the "0.8·σ·√T" rule)
    ATM implied vol (closed form): sigma_N = C_ATM · √(2π/T)

    P(ATM call buyer profits)   = P(X > a)    = 1 − Φ(1/√(2π))  ≈ 0.3450   (any T)
    P(straddle buyer profits)   = P(|X| > 2a) = 2(1 − Φ(2/√(2π))) ≈ 0.4249 (any T)
    Median spread: P(|X| ≤ α) = 1/2  ⇒  α = 0.674490·sigma_T = 1.69070·k·√t

### 3.7 The 1900 prime contract system

A prime has **fixed premium h** and solved transaction level. Variables: m = foot of the
option relative to the forward (≈ strike − F); m + h = "true spread" (transaction level −
forward). Payoff to the buyer at declaration: −h for X ≤ m; X − (m+h) for X > m
(equivalently (X − m)⁺ − h). Fair-game condition (Bachelier's integral equation):

    h + m·∫_m^∞ p dx = ∫_m^∞ x·p dx        ⇔        h = E[(X − m)⁺] = C(F, F+m, sigma_N, T)

So pricing a prime = **inverting the call formula in strike space**: given h, solve for m.
Derivatives: dh/dm = −P(X > m); d²h/dm² = p(m).

    Approximate law (paper):  h·(m + h) ≈ a²        (premium × spread ≈ k²·t)
    Series (paper):           h = a − m/2 + m²/(2πa) − m³/(6? ...)   — the paper's own
    expansion; implement the EXACT closed form and use the truncated series only as a
    cross-check near m = 0. Do not use the paper's asymptotic tail series for computation
    (it diverges; the paper says so).

Also: exercise probability P(X > m) = Φ(−m/sigma_T); profit probability P(X > m + h).

### 3.8 (B11, B12, B13) First-passage machinery

Level c > 0 (one-sided; by symmetry handle c < 0 via reflection):

    Touch probability:   P_touch(c, T) = P( max_{s≤T} X_s ≥ c ) = 2·(1 − Φ(c/sigma_T))
                         ("touch = 2 × terminal-tail" — the reflection principle)
    FP time density:     f(τ) = c / (sigma_N·√(2π)·τ^{3/2}) · exp(−c²/(2·sigma_N²·τ))
    Mode:                τ* = c² / (3·sigma_N²)      (= T/(6π) ≈ T/18.85 when c = a;
                                                      = 2T/(3π) ≈ T/4.71 when c = 2a)
    Median (absolute):   τ_med : Φ(c/(sigma_N·√τ_med)) = 3/4 ⇒ τ_med = c²/(z_{0.75}²·sigma_N²)
                         ≈ 2.1981·c²/sigma_N²  (z_{0.75} = 0.674490); ≈ 6.59 × mode
    Mean:                infinite (Lévy distribution) — document; test by divergence
    Relative median within horizon T:  solve  1 − Φ(c/(sigma_N·√T_rel)) = (1/2)·(1 − Φ(c/sigma_T));
                         c = a ⇒ T_rel ≈ 0.178·T (paper prose: "first fifth");
                         c = 2a ⇒ T_rel ≈ 0.410·T (paper: "first four-tenths")

    Absorbed (no-touch) density on x < c (method of images):
        p_abs(x, T) = (1/(sigma_T)) · [ φ(x/sigma_T) − φ((2c − x)/sigma_T) ]
    Invariants: p_abs ≥ 0 on x < c; ∫_{−∞}^{c} p_abs dx = 1 − P_touch(c, T).

### 3.9 Take-profit strategy ("effective expectation")

Strategy: open a long at 0; resell on first touch of +c; otherwise liquidate at T.
Positive effective expectation (our derived closed form, with u := c/sigma_T):

    E⁺(c, T) = c·P_touch + ∫_0^c x·p_abs(x,T) dx
             = 2c·(1 − Φ(2u)) + sigma_T·( φ(0) − φ(2u) )

Algebraically identical to Bachelier's printed form
E = c + k√t·(1 − e^{−c²/(π k² t)}) − c·Θ(c/(√π·k·√t)) with Θ = erf — the equivalence proof
is a required symbolic/numeric test. Limits: c→∞ ⇒ E⁺ → a; c→0 ⇒ E⁺ → 0.
Computed targets: E⁺(a) = 0.6975·a; E⁺(2a) = 0.9411·a (independent re-derivations; the
paper's printed values are unreadable in the source — do NOT hard-code from the PDF).
Supporting outputs: resale expectation c·P_touch; P(profit | no touch) =
∫_0^c p_abs dx and its complement; conditional loss expectation from the absorbed density.

### 3.10 Modern extensions (flagged as extensions, not paper content)

    Discounted Bachelier:  C = DF(T) · [ (F−K)·Φ(d) + sigma_N·√T·φ(d) ],  DF = e^{−rT}
    Generalized carry:     F = S·e^{(r−q)·T}  (or cost-of-carry b per dlab convention);
                           spot Greeks via chain rule ∂F/∂S = e^{(r−q)T}
    BS bridge (near ATM, short T):  sigma_N ≈ S·sigma_LN;  exact ATM match:
                           sigma_N = sigma_LN·S·(1 + O(sigma_LN²·T)) — implement the
                           translation as sigma_N s.t. Bachelier ATM = BS ATM, plus the
                           first-order rule; validate convergence numerically.

### 3.11 (B14) Carry / true price (paper-units, replication module)

    b = (coupon accrual over n days − contango C) / n      (3% Rente: 25 centimes per 30 days)
    true price (m days ahead) = quoted price + m·b
    Directional probability over n days:  P(gain) = Φ( drift_n / sigma_{T=n} )
        forward purchase: drift_n = n·b;   cash purchase: drift_n = coupon accrual (25n/30)
    Buyer's mathematical advantage over n days: (a + n·b) / (2a + n·b)

### 3.12 Calibration estimators (modern module)

For daily deviations ΔX from the forward/true price:
    sigma_N_hat = std(ΔX) / √(Δt)                    (primary)
    k_hat       = mean(|ΔX|) / 2  per √day           (Bachelier-style: E|X| = 2k for 1 day;
                                                      equivalently a = E[X⁺] = k)
Both reported; agreement is a normality diagnostic (ratio ≈ 1 under the model since
E|X| = sigma·√(2/π) ⇒ mean|ΔX|/2 = sigma_N·√(1/2π)... implement exactly: k = sigma_N/√(2π),
so k_hat consistency check is mean(|ΔX|)/2 ≈ std(ΔX)/√(2π)). Day-count conversion
centimes/√day ↔ price/√year is explicit, never implicit.

### 3.13 Calls-of-more (order n, paper contract)

Buy at spread r above forward: payoff = −r + ... structure = 1 forward at r plus (n−1)
embedded calls struck at r. Fair-game condition and reduced root-finding form:

    r = (n−1) · E[(X − r)⁺]        ⇔  with u := r/sigma_T:  u·(n − (n−1)·Φ(u)) = (n−1)·φ(u)

    Roots (computed, to be reproduced by the solver):
        n = 2: u* ≈ 0.27600 ⇒ r ≈ 0.6918·a   (paper prose: "about two-thirds of a")
        n = 3: u* ≈ 0.43670 ⇒ r ≈ 1.0946·a   (paper prose: "greater by about one tenth")
    Success probabilities (time-invariant): P(X > r): n=2 ≈ 0.40, n=3 ≈ 0.33 (prose-level;
    compute exactly from u*).
    Positive expectation: [n/(n−1)]·r.

---

## 4. Figures, Charts, and Graphics

All of the paper's figures are **schematic line drawings reproducible from formulas alone**
— none encodes data that must be scraped. The paper's numeric **tables** are a different
story (see 4.8).

1. **Figs. 1–2 (equivalent/true prices):** piecewise-linear price paths under carry —
   cash line slope b vs. forward step-and-slope with contango jumps. Reproduce from §3.11
   with (coupon rate, contango) inputs. Illustrative only; no data needed.
2. **Fig. 3 (forward payoff):** y = x line through origin. Trivial.
3. **Figs. 4, 6 (prime payoff):** hockey stick: −h below foot m, slope-1 above; Fig. 6 is
   the negative-foot (m < 0) case. Inputs: (h, m). Reproduce from §3.7 payoff.
4. **Fig. 5 (pricing setup):** density with marked m, m+h regions — density from §3.2 +
   vertical markers.
5. **Figs. 7–10 (combination payoffs):** forward vs. short prime (covered-call shape);
   forward vs. short pair of primes (ratio/strangle shape); long big-premium vs. short
   small-premium (bull spread); long big vs. short pair of small (ratio spread). Each is a
   sum of §3.7 payoffs with the paper's example quotes; where the example's numeric quotes
   are unreadable in the source, use the calculated true spreads from solving §3.7 at
   h ∈ {50, 25, 10}, a = 27.38 — and label them "calculated," not "as printed."
6. **Fig. 11 (absorbed density, curve DKM):** free Gaussian minus image term (§3.8);
   plot free density, image, and difference with barrier c marked.
7. **New (not in paper) recommended figures:** density fan vs. T (√t widening); h(m) curve
   with −dh/dm = exercise probability and d²h/dm² = density overlays; first-passage density
   with mode/median markers; touch-probability "2× rule" vs. MC paths; Bachelier-vs-BS
   price and vol-translation error surfaces.
8. **Non-replicable without external data:** every "Observed" column in the paper's tables
   (option spreads, exercise frequencies, profit frequencies, touch counts such as
   "33 of 60 months within ±46c", "815 of 1,452 days within ±9c"). Underlying data is the
   Cote de la Bourse et de la Banque 1894–1898 — not available. The **"Calculated"
   columns ARE replicable** from (b = 0.264, k = 5) via §3.7–§3.11 and are acceptance
   targets (§9.6). Do not invent observed values; where the spec quotes observed counts,
   they were read from rasterized pages 27–28 and may be displayed as historical facts but
   never used as model-validation targets.

Plotting lives at the application layer (sandbox `#%%` scripts / examples), per dlab's
no-pandas-no-plotting-in-models rule; replication functions return arrays/dicts.

---

## 5. Proposed Python Architecture

Follows DESIGN.md principles: one pricing contract, vectorized broadcasting over
F/K/sigma/T, generalized carry, determinism (seeded `numpy.random.Generator`), numpy+scipy
only inside `models/`.

```
src/dlab/
├── models/
│   └── bachelier.py          # NEW — normal-model pricer under the standard contract:
│                             #   price(option: Option, mkt: Market, *, discounted: bool=...)
│                             #     -> PricingResult (price, GreekVector, diagnostics)
│                             #   analytic Greeks (§3.4), T→0/sigma→0 limits, stable tails
├── vol/
│   └── implied.py            # EXTEND — implied_normal_vol(price, F, K, T, right):
│                             #   ATM closed form sigma_N = C·√(2π/T); otherwise bracketed
│                             #   Brent on the monotone vega>0 map; diagnostics on bounds
│                             #   [optional later: Choi/Le Floc'h rational approximations]
├── bachelier/                # NEW research subpackage (paper machinery)
│   ├── __init__.py
│   ├── first_passage.py      # touch_prob, fp_density/cdf, fp_mode/median,
│   │                         #   relative_median(c, T), absorbed_density, no_touch_mass
│   ├── primes.py             # Prime(h)->solve m; SimpleOption (m=0, value a);
│   │                         #   Straddle; CallOfMore(n)->solve r (§3.13);
│   │                         #   payoff(), fair_value(), p_exercise(), p_profit(),
│   │                         #   payoff_diagram(grid) for every contract
│   ├── strategies.py         # TakeProfit(c, T): effective_expectation (closed form §3.9
│   │                         #   + quadrature cross-check), resale/no-resale decomposition
│   ├── calibration.py        # sigma_N_hat, k_hat estimators (§3.12), unit conversions
│   ├── carry.py              # paper-units true price, b from (coupon, contango),
│   │                         #   trading-day conventions (365/307 paper; 252 modern)
│   └── replication.py        # reproduce_1900(): a=5√t table, median spreads (±46c/mo,
│                             #   ±9c/day), directional probs (0.55/0.64/0.89),
│                             #   calculated spread tables at h∈{50,25,10},
│                             #   exercise/profit probability tables — returns DataFrById?
│                             #   -> plain dict/ndarray (no pandas in package)
└── tests/
    ├── test_bachelier.py             # pricing, Greeks, parity, limits, identities
    ├── test_bachelier_implied.py     # inversion round-trips, edge cases
    ├── test_bachelier_first_passage.py
    ├── test_bachelier_primes.py
    └── test_bachelier_replication.py # §9.6 numeric targets
```

**Data structures:** reuse `core.instruments.Option`, `core.market.Market`,
`core.result.PricingResult/GreekVector`. Market→forward mapping via the existing
generalized-carry field. New light dataclasses in `dlab/bachelier`: `PrimeQuote(h, m,
spread)`, `FirstPassageResult(p_touch, mode, median, ...)`, `TakeProfitResult(...)`.

**Dependencies between modules:** `models/bachelier.py` is self-contained (numpy/scipy);
`bachelier/*` imports the pricer; `replication.py` imports `carry`, `primes`,
`first_passage`; `vol/implied.py` extension imports the pricer; `measures` gains only a
test-level cross-link (no runtime dependency).

**MC validation dependency:** `models/monte_carlo.py` currently generates GBM/Euler paths.
Add an **exact-ABM path mode** (X_{t+Δ} = X_t + sigma_N·√Δ·Z) to the shared path engine so
first-passage and pricing tests can reuse the existing seeded MC infrastructure (touch
detection needs per-step max tracking; note discrete-monitoring bias vs. continuous
barrier — use fine steps and/or a Brownian-bridge touch correction, see §6.5).

**Reusable beyond this project:** the normal pricer (rates/spread options), implied normal
vol, first-passage toolkit (knock-outs, stop-loss touch probabilities for the exposure
engine), absorbed-density machinery (future barrier-option work), the calibration unit
conversions.

---

## 6. Implementation Logic

### 6.1 Vanilla pricing & Greeks (`models/bachelier.py`)
- Inputs: F (or S + carry), K, sigma_N ≥ 0, T ≥ 0, right ∈ {call, put}, discounted flag + r.
- Process: compute sigma_T = sigma_N·√T; d = (F−K)/sigma_T; apply §3.3/§3.4 with
  broadcasting. Edge branch: sigma_T == 0 ⇒ intrinsic, Greeks by limit (Delta = 1{F>K},
  Gamma/Vega → 0 off-ATM; document ATM singularity Gamma ~ φ(0)/sigma_T → ∞).
- Numerical stability: `scipy.special.ndtr` for Φ; for |d| ≳ 8 compute C via the
  asymptotic-safe combination (price → 0 gracefully, no catastrophic cancellation in
  (F−K)Φ(d) + sigma_T φ(d); optionally erfcx-based log-price for diagnostics).
- Validation: identities §9.2; MC agreement within 3·SE; parity harness.

### 6.2 Implied normal vol (`vol/implied.py`)
- ATM (|F−K| < tol): closed form. Else: verify price within rational bounds
  [intrinsic, intrinsic + sigma_max-cap); Brent on sigma ↦ price (strictly increasing,
  vega > 0), bracket [tiny, generous multiple of |F−K| and price-based bound].
- Edge cases: price ≤ intrinsic ⇒ diagnostic (return NaN + reason, matching the dlab
  rational-bounds pattern); tiny vega near expiry ⇒ document precision loss.
- Validation: round-trip price→vol→price to 1e-10 across a (moneyness × T × sigma) lattice.

### 6.3 Prime inversion (`primes.py`)
- Given h, a (equivalently sigma_T): solve E[(X−m)⁺] = h for m. Function is strictly
  decreasing in m from +∞ to 0 ⇒ unique root; Brent with bracket from the approximate law
  m ≈ a²/h − h (and its reflection) widened to safety. h > a ⇒ m < 0; h = a ⇒ m = 0 exact
  (short-circuit). Then spread = m + h, p_exercise = Φ(−m/sigma_T), p_profit =
  Φ(−(m+h)/sigma_T).
- Calls-of-more: solve §3.13's u-equation with Brent on u ∈ (0, u_hi]; verify against the
  two computed roots.

### 6.4 First passage (`first_passage.py`)
- Closed forms throughout (§3.8). relative_median solves a one-dimensional monotone
  equation (Brent). Absorbed density guards: return 0 for x ≥ c; warn if evaluated with
  c ≤ 0 (use symmetry transform instead).
- Infinite mean: expose `fp_mean()` returning `inf` with a docstring, plus a
  truncated-mean function for finite-horizon uses.

### 6.5 MC validation layer
- Exact ABM paths (no discretization error in the terminal law); barrier touch on a
  discrete grid **underestimates** continuous touch — correct with per-step
  Brownian-bridge crossing probability p_cross = exp(−2·(c−x_i)·(c−x_{i+1})/(sigma_N²·Δ))
  (clip at 0 when either endpoint ≥ c), or demonstrate convergence in Δ. This is a
  **proposed** standard technique — mark as such in code comments and verify against the
  closed form (which is the point of the test).

### 6.6 Take-profit strategy (`strategies.py`)
- Implement closed form §3.9; cross-check by (i) quadrature of ∫_0^c x·p_abs dx + c·P_touch,
  (ii) MC with bridge correction, (iii) symbolic/numeric equivalence to Bachelier's printed
  form. Decompose outputs (resale part, no-resale profit/loss parts, conditional means).

### 6.7 Replication (`replication.py`)
- Fixed paper constants: b = 0.264, k = 5, coupon 25c/30d, 307 trading days. Produce the
  §9.6 table programmatically; every output labeled "calculated"; no observed-column
  fabrication.

### 6.8 Performance
- Everything closed-form and vectorized; no hot loops. Root-finders (implied vol, prime
  inversion) vectorize via `np.vectorize`/loop at acceptable cost for Phase 1; note
  Newton-with-analytic-vega as a later optimization. MC only in tests.

---

## 7. Assumptions and Open Questions

### Confirmed (established in conversation / source)
1. Model: driftless ABM relative to the forward; Gaussian density; all B1–B14 formulas.
2. Paper has **no discounting and no replication argument**; pricing is fair-game
   expectation. k is used both as historical estimate and pricing input (P = Q in-paper).
3. Prime mechanics: fixed premium h, solved spread; h = E[(X−m)⁺]; abandonment at
   declaration day.
4. Calibration constants (read from rasterized pages): b = 0.264 centimes/day,
   k = 5 centimes/√day, 3% Rente 1894–1898; 365/307 trading-day convention;
   verified empirical checks listed in §9.6 group R.
5. The translation PDF's numerals do not survive text extraction (process constraint).

### Proposed (reasonable, needs validation/sign-off)
1. Primary parametrization sigma_N (annualized, price units), with k and paper units
   confined to `carry.py`/`replication.py` + explicit converters.
2. `discounted: bool` flag on the pricer (default **off** to match the paper in research
   modules; default **on**? — see Unresolved 3) and generalized carry per DESIGN.
3. Architecture split: thin `models/bachelier.py` + `dlab/bachelier/` research subpackage
   (mirrors the drafted variance-swaps and BS-1973 spec patterns).
4. Add exact-ABM mode to the shared MC engine; Brownian-bridge barrier correction.
5. Brent-based inversions with analytic-derivative Newton as later optimization.
6. Modern 252-day convention for desk-facing calibration; 365/307 only in replication.
7. The derived closed form for E⁺ (§3.9) and the computed targets 0.6975a / 0.9411a.
8. Treat 15.811 (not 16.13) as the 10-day a-table value pending PDF re-read.

### Unresolved (could materially change implementation — human decision required)
1. **Module placement final call:** `models/bachelier.py` + `bachelier/` subpackage as
   proposed, or fold first-passage into a future shared `dlab/barriers` module?
2. **Exposure-engine contract:** should Bachelier Greeks be reported in forward space
   (∂/∂F) or spot space (∂/∂S via carry chain rule) for the Phase-3 aggregator? (BS module
   precedent should govern — audit before coding.)
3. **Discounting default** for `models/bachelier.py` in desk use (on, with Market.r) vs.
   paper-faithful (off). Affects parity tests and exposure comparability with BS.
4. **Day-count for sigma_N quoting** on the desk: ACT/365 vs. 252 trading days.
5. **Target underlyings for first desk use** (spread series from stat-arb? rate-like
   inputs?) — determines which calibration data adapters to build (Flask/SQL layer is out
   of scope here but the output schema should anticipate it).
6. **1894–1898 Rente data**: none available; confirm we accept calculated-only
   replication, or whether a proxy historical dataset should be sourced.
7. Whether `vol/implied.py` gets the rational-approximation fast path now or later.
8. Re-verification of the two translator-corrected errata and the 10-day table digit
   against the PDF images (quick task, blocks nothing).

---

## 8. Implementation Priorities

**Phase 1 — Minimal working implementation.**
Deliverables: `models/bachelier.py` (price + Greeks, undiscounted + flag), implied normal
vol, parity integration. Acceptance: §9.2 identities at 1e-12; round-trip implied vol
1e-10; MC terminal-law agreement within 3·SE; vectorization over broadcast grids; all
existing dlab tests still green.

**Phase 2 — Mathematical and statistical validation.**
Deliverables: first_passage.py + MC bridge validation; B-L exact-identity test wired to
`dlab.measures`; property tests (monotonicity in sigma, convexity in K, density
normalization). Acceptance: §9.3–§9.4 pass; touch 2×-rule reproduced by MC within 3·SE;
absorbed-density mass identity to 1e-10.

**Phase 3 — Extensions and contracts.**
Deliverables: primes.py (prime inversion, calls-of-more, straddles, payoff diagrams),
strategies.py (take-profit), BS-bridge translation utilities, discounted variant.
Acceptance: §9.5 targets; equivalence proof test for E⁺; payoff diagrams reproduce Figs.
3–10 shapes from contract objects alone.

**Phase 4 — Research replication, visualization, reporting.**
Deliverables: replication.py with full 1900 calculated-table suite; sandbox `#%%` figure
scripts (density fan, h(m) with B-L overlays, FP density, Fig. 11); short results note
appended to the reference file's CHANGELOG. Acceptance: §9.6 group R reproduced to the
stated precision; figures generated headlessly.

---

## 9. Verification and Testing

### 9.1 Framework
pytest (`python -m pytest` per environment convention), seeded Generators, tolerance
constants centralized. Property-based tests (hypothesis) optional but recommended for
monotonicity/convexity.

### 9.2 Analytic identities (tol 1e-12 unless noted)
- C − P = F − K (undiscounted); = DF·(F−K) (discounted).
- Delta_call − Delta_put = 1; ∂C/∂K = −Φ(d); ∂²C/∂K² = Gamma (finite-diff cross-check 1e-6).
- Vega = √T·φ(d); ATM: C = sigma_N·√(T/2π); C(F=K, sigma=1, T=1) = 0.3989422804014327.
- Homogeneity: C(F+s, K+s, ·) = C(F, K, ·) (translation invariance — normal-model
  signature, distinguishes it from BS).
- Limits: T→0, sigma→0 → intrinsic; monotone increasing in sigma; convex in K.
- Density integrates to 1; satisfies the forward PDE at sampled points (finite-diff, 1e-6).

### 9.3 First-passage invariants
- P_touch = 2·(1 − Φ(c/sigma_T)) vs. bridge-corrected MC (3·SE).
- ∫ f(τ) dτ over (0, T] = P_touch(c, T) (quadrature 1e-8); mode = c²/(3·sigma_N²);
  median/mode ≈ 6.59; truncated mean grows ∝ √T (divergence check).
- Absorbed density: ≥ 0, mass = 1 − P_touch (1e-10); MC histogram agreement.
- Relative medians: c = a ⇒ T_rel/T = 0.178 ± 0.001; c = 2a ⇒ 0.410 ± 0.001.

### 9.4 Cross-model / cross-module
- `dlab.measures` numerical B-L on Bachelier call grid recovers φ(d)/sigma_T.
- Bachelier vs. BS: with sigma_N = S·sigma_LN, ATM price ratio → 1 as sigma_LN²·T → 0
  (tabulated convergence rate test, no fixed tolerance — assert monotone approach).
- Exact-ABM MC terminal moments: mean 0, var sigma_N²·T within SE.

### 9.5 Contract targets (computed in this research; re-derive, don't trust blindly)
- P(ATM buyer profits) = 1 − Φ(1/√(2π)) = 0.3450 (±0.0001), time-invariant across T grid.
- Straddle buyer 0.4249; median spread α = 0.674490·sigma_T = 1.69070·k√t.
- Prime round trip h→m→h 1e-10; h = a ⇒ m = 0 exact; dh/dm = −Φ(−m/sigma_T) (FD check).
- Calls-of-more: u*₂ = 0.2760 ± 0.0005 (r ≈ 0.6918a); u*₃ = 0.4367 ± 0.0005 (r ≈ 1.0946a).
- Take-profit: E⁺(a) = 0.6975a; E⁺(2a) = 0.9411a (±0.0005); closed form = quadrature = MC;
  equivalence with Bachelier's printed form (erf identity) to 1e-12; limits c→∞ ⇒ a, c→0 ⇒ 0.

### 9.6 Group R — 1900 replication targets (paper units; verified from rasterized pages)
- a = 5√t: {10d: 15.811*, 20d: 22.361, 30d: 27.386, 45d: 33.541}; single trading day
  a₁ = 5.45, b₁ = 0.313. (*see transcription flag §2.1.)
- Median spread: 1 month ±46c (compute: 0.674490·5√(2π)·√30 = 46.3 → matches paper's 46);
  1 trading day ±9c (9.2).
- Directional: forward 1-month (nb = 7.91, a = 27.38) P(rise) = 0.55; cash 30d (drift 25)
  P = 0.64; cash 1y (drift 300, a = 95.5) P = 0.89. All = Φ(drift/(2.50663·a)).
- Calculated prime spreads at h ∈ {50, 25, 10} across the paper's horizons via §6.3
  (regression-test the values our solver produces; paper's printed table unreadable —
  our calculated outputs become the stored baseline, labeled as such).
- Exercise probabilities ≈ {3/4, 1/2, 1/4} and profit probabilities ≈ {0.40, 0.30, 0.20}
  at prose precision (±0.05) for the three premium classes at 30 days.
- **Impossible to replicate exactly:** every observed/empirical column (source data
  unavailable; see §4.8). Tests must not reference them.

---

## 10. Coding Agent Handoff

### 10.1 Recommended execution order
1. Audit existing `core/` dataclasses, BS module conventions (Greek spaces, theta sign,
   carry handling), `vol/implied.py`, and MC engine — mirror them exactly.
2. `models/bachelier.py` + tests (§9.2). 3. Implied normal vol + tests. 4. Exact-ABM MC
   mode + terminal-law tests. 5. `first_passage.py` + bridge MC (§9.3). 6. `primes.py`
   (§9.5). 7. `strategies.py` incl. equivalence proof test. 8. `carry.py`/`calibration.py`.
9. `replication.py` (§9.6). 10. Sandbox figures. 11. Docs + reference-file CHANGELOG entry.

### 10.2 Critical dependencies
- `core.instruments/market/result` contracts; existing parity/convergence test harness;
  MC engine extension point; `dlab.measures` B-L function (test-only import);
  numpy/scipy only inside the package; `python -m pytest` invocation.

### 10.3 Major technical risks
- **Sign/parametrization bugs:** m = K − F vs. d = (F−K)/sigma_T; k vs. sigma_N (√(2π)
  factor); 2π vs. √(2π) throughout Bachelier's forms. Mitigate with §9.2 identity wall.
- Tail numerics (|d| large), T→0 branches, vega→0 inversion instability.
- Discrete-monitoring bias in MC barrier tests (bridge correction or convergence study).
- Misuse of the paper's divergent asymptotic series — exact forms only in production paths.
- Unit confusion between paper modules (centimes/days/307) and modern modules
  (price/years/252-or-365): enforce explicit converter functions, never implicit.

### 10.4 Decisions requiring human review before/while coding
The eight Unresolved items in §7 — most urgently: module placement (U1), Greek space for
the exposure engine (U2), discounting default (U3), day-count (U4). Per project working
rules: **no code touching the repo before conceptual sign-off** on these.

### 10.5 Definition of completion
All phases' acceptance criteria green under `python -m pytest`; full §9 suite passing at
stated tolerances; no regression in the existing 43+ tests; replication table generated
headlessly and committed as the labeled "calculated" baseline; sandbox figure scripts run
clean; CHANGELOG entries added to this spec and the companion reference file; Unresolved
items either resolved and recorded here, or explicitly deferred with rationale.
