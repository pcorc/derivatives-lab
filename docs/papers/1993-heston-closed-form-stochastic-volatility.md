# Project Reference: Heston (1993), "A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options"

*The Review of Financial Studies, Vol. 6, No. 2 (1993), pp. 327–343.* | The founding paper of characteristic-function option pricing and the industry-standard equity stochastic-volatility model.

**Status:** v1.1 (2026-07-13) — v1.0 read in full from the original PDF; v1.1 merges the unique content of the earlier duplicate reference (`quant_finance_paper_reference.md`, now retired) — see §1.5b. Its cross-paper concept index moved to [`INDEX.md`](INDEX.md).
**Companions:** `../stochastic-volatility-models.md` §3.1 (family context) · `../option-pricing-models.md` §7 (Model 6 + reference-code bug study) · `2002-hagan-sabr-managing-smile-risk.md` (the other pillar of the SV literature).

---

## 1.0 TL;DR

Heston makes variance a mean-reverting square-root (CIR) process *correlated with the asset*, and — the real innovation — solves for the European option price via **characteristic functions**, giving a closed form fast enough to calibrate. Correlation ρ controls **skewness** of returns (and therefore the ITM-vs-OTM pricing tilt); vol-of-vol σ controls **kurtosis** (the wings-vs-ATM tilt); ATM options price almost identically to Black-Scholes. The solution *technique* — guess an exponential-affine characteristic function, reduce the PDE to ODEs, invert by Fourier integral — outlived even the model: it is the engine behind Bates, double Heston, and much of modern affine pricing.

---

## 1.1 High-Level Summary

**The problem.** Black-Scholes assumes normally distributed (log) returns with known constant variance. Its known strike biases (Rubinstein 1985) and poor performance on currency options are symptoms of that variance assumption. Earlier stochastic-vol fixes existed — Scott (1987), Hull-White (1987), Wiggins (1987) — but had **no closed form**, requiring numerical solution of 2-D PDEs; Stein-Stein (1991) had tractability but only by assuming volatility *uncorrelated* with spot, which kills exactly the skewness effects that matter.

**The model.** Spot follows a diffusion whose variance $v(t)$ follows the familiar CIR square-root process, with $\text{corr}(dz_1, dz_2) = \rho$ *unrestricted*. (Elegant detail: Heston derives the variance SDE by applying Itô to Stein-Stein's Ornstein-Uhlenbeck process for $\sqrt{v}$ — the square-root process is what an OU volatility *implies* for variance.)

**The solution.** By analogy with Black-Scholes, guess $C = S P_1 - K P(t,T) P_2$, where $P_2$ is the risk-neutral probability of finishing in the money and $P_1$ is the delta-like "share measure" probability. The $P_j$ have no closed form — but their **characteristic functions do**, in exponential-affine form $f_j = e^{C(\tau) + D(\tau)v + i\phi x}$, with $C, D$ solving ordinary (Riccati) differential equations. One numerical Fourier inversion integral per probability, evaluable "in a fraction of a second on a microcomputer" (1993!), recovers the price.

**The findings.** Simulation against variance-matched Black-Scholes shows: ρ tilts skewness (ρ > 0 fattens the right tail → raises OTM calls, lowers ITM; ρ < 0 the mirror image — the equity-skew case); σ adds kurtosis (raises both far wings, lowers near-the-money); ATM prices barely move. The model extends to stochastic interest rates, bond options, and FX options, and the appendix shows the technique applies to Stein-Stein *with* correlation and (via Bates 1992) to jump-diffusions.

---

## 1.2 Elementary Explanation

**What's random here?** In Black-Scholes, the "wiggle size" of the stock is a fixed dial. Heston lets the dial itself wander — it drifts back toward a long-run setting (mean reversion), wanders faster when it's high (the √v scaling), and — crucially — its wanderings are *linked* to the stock's moves (correlation ρ).

**Why does the link matter?** Think about what a negative link does to the return distribution: when the stock falls, volatility rises, so down-moves happen in a high-turbulence regime and get stretched further down — a fat left tail. Up-moves happen in calm regimes — a thin right tail. That asymmetry *is* skewness, and priced into options it *is* the equity skew: OTM puts cost more (in vol terms) than OTM calls. No link, no skew — only symmetric fat tails from the vol-of-vol (kurtosis), which raises both wings. This one-paragraph decomposition — **ρ owns skew, σ owns smile curvature** — is the single most useful intuition in the paper and the reason calibrated parameters are interpretable.

**Why is the math trick a big deal?** You can't write the probability that the option finishes in the money in closed form. But probabilities have a "fingerprint" — the characteristic function (a Fourier transform) — and for this model the fingerprint has a simple exponential form you *can* write down. Knowing the fingerprint, one well-behaved integral recovers the probability. It's like being unable to describe a face directly but having a perfect formula for its hologram, plus a machine that turns holograms back into faces.

**What's the "price of volatility risk"?** Vol can't be hedged with the stock alone, so investors may demand a premium for bearing it. Heston models that premium as λv (justified by a consumption-CAPM argument), and shows it simply *rescales* the risk-neutral parameters: pricing uses κ* = κ + λ and θ* = κθ/(κ+λ). Practically: the parameters you calibrate from option prices are the risk-neutral ones — already λ-adjusted — and they will *not* match parameters estimated from the return time series. The gap is the variance risk premium (our SV doc's P-vs-Q wedge, §2, made precise).

---

## 1.3 Key Equations (Labeled)

**(H1) Spot dynamics:** $\; dS = \mu S\,dt + \sqrt{v(t)}\,S\,dz_1$

**(H2) Variance dynamics (CIR / square-root):** $\; dv = \kappa(\theta - v)\,dt + \sigma\sqrt{v}\,dz_2, \qquad \text{corr}(dz_1, dz_2) = \rho$

*(Derivation note: if $d\sqrt v = -\beta\sqrt v\,dt + \delta\,dz_2$ (OU, à la Stein-Stein), Itô gives $dv = (\delta^2 - 2\beta v)dt + 2\delta\sqrt v\,dz_2$ — i.e., (H2) with $\kappa = 2\beta$, $\theta = \delta^2/2\beta$, $\sigma = 2\delta$.)*

**(H3) Pricing PDE** (any claim $U(S, v, t)$; λ(S,v,t) = price of volatility risk, taken as λv):

$$\tfrac12 v S^2 U_{SS} + \rho\sigma v S\,U_{Sv} + \tfrac12 \sigma^2 v\,U_{vv} + rS\,U_S + \{\kappa[\theta - v] - \lambda v\} U_v - rU + U_t = 0$$

**(H4) Solution ansatz:** $\; C(S, v, t) = S\,P_1 - K P(t,T)\,P_2$, with $x = \ln S$; $P_2 = \Pr^{\mathbb Q}[x(T) \ge \ln K]$, $P_1$ its share-measure analog. Parameters: $u_1 = \tfrac12,\ u_2 = -\tfrac12,\ a = \kappa\theta,\ b_1 = \kappa + \lambda - \rho\sigma,\ b_2 = \kappa + \lambda$.

**(H5) Characteristic functions (exponential-affine):**

$$f_j(x, v, t; \phi) = \exp\{C(\tau;\phi) + D(\tau;\phi)\,v + i\phi x\}, \qquad \tau = T - t$$

$$C = r\phi i \tau + \frac{a}{\sigma^2}\left\{(b_j - \rho\sigma\phi i + d)\tau - 2\ln\!\left[\frac{1 - g e^{d\tau}}{1 - g}\right]\right\}, \qquad
D = \frac{b_j - \rho\sigma\phi i + d}{\sigma^2}\left[\frac{1 - e^{d\tau}}{1 - g e^{d\tau}}\right]$$

$$g = \frac{b_j - \rho\sigma\phi i + d}{b_j - \rho\sigma\phi i - d}, \qquad
d = \sqrt{(\rho\sigma\phi i - b_j)^2 - \sigma^2(2 u_j \phi i - \phi^2)}$$

**(H6) Fourier inversion:** $\; P_j = \dfrac12 + \dfrac1\pi \displaystyle\int_0^\infty \text{Re}\!\left[\frac{e^{-i\phi\ln K} f_j(x, v, T; \phi)}{i\phi}\right] d\phi$

**(H7) Risk-neutralized variance process:** $\; dv = \kappa^*[\theta^* - v]\,dt + \sigma\sqrt v\,dz_2$, with $\kappa^* = \kappa + \lambda$, $\theta^* = \kappa\theta/(\kappa + \lambda)$. Prices depend *only* on the starred (risk-neutral) parameters.

---

## 1.4 Section-by-Section Walkthrough

**§1 — Stochastic Volatility Model.** Sets up (H1)–(H2); constant rate r for now. The pricing PDE (H3) needs the volatility risk premium λ(S,v,t) since vol isn't spanned by the stock; Breeden's consumption model plus CIR general-equilibrium consumption dynamics motivate λv (proportional to variance) — though the *pricing* result is arbitrage-based and doesn't hang on that equilibrium story. Guessing (H4) reduces the problem to two PDEs for $P_1, P_2$, interpreted as risk-neutralized ITM probabilities. Their characteristic functions solve the *same* PDEs with terminal condition $e^{i\phi x}$; the affine guess (H5) reduces everything to two ODEs (a Riccati for D, a quadrature for C) — solved explicitly. Inversion via (H6): the integrand is smooth and decays fast; and one need not recompute the CF when re-striking (evaluate once, reuse across K — the paper's footnote 3, and the reason surface calibration is cheap).

**§2 — Bond options, currency options, extensions.** Time-dependent spot vol $\sigma_S(t)\sqrt{v}$ handles discount-bond underlyings (vol must vanish at maturity so the bond pulls to par); bond-price dynamics share the same v(t) for parsimony. The five-variable FX PDE would be numerically infeasible, but a Garman-Kohlhagen-style substitution $C = S F(t,T) P_1 - K P(t,T) P_2$ collapses it back to the same machinery with time-dependent coefficients — CF still exponential-affine, with C(τ), D(τ) from ODEs (closed form availability depending on the term-structure model). Also notes American options can be handled by bolting on the **Barone-Adesi & Whaley (1987)** early-exercise approximation — a direct bridge to our master doc's Model 5.

**§3 — Effects on option prices.** The simulation section that built the intuition canon. Default parameters (roughly Knoch's yen/DM currency-option estimates): κ* = 2, θ* = 0.01, v = 0.01, σ = 0.1, T = 0.5, r = 0, K = 100. Findings, always vs. variance-matched BS: (i) ρ > 0 → fat right/thin left tail → OTM calls richer, ITM cheaper; ρ < 0 exactly mirrored (the equity case); price differences peak around ±$0.10 on a ~$2.8 ATM option — small in dollars, decisive in IV space. (ii) σ → symmetric fat tails → wings richer, ATM cheaper, little skew effect. (iii) ATM: stochastic-vol and BS prices nearly identical — "all option models with the same variance are equivalent for at-the-money options," which explains much of BS's empirical resilience. (iv) With positive mean reversion, variance has a steady state; long-horizon returns are asymptotically normal with variance θ* per unit time — so **BS should work well for long-dated options** while short-dated wings are where SV earns its keep. (v) The θ* implied by options ≠ time-series θ, and the wedge's sign is the sign of λ — one could estimate λ from returns on vol-hedged option positions.

**§4 + Appendix.** Conclusions stress the technique's generality; the appendix derives the CF (martingale condition → Fokker-Planck → affine guess → ODEs, following Ingersoll), then shows Stein-Stein *with* correlation solves the same way with an extra $E(\tau)\sqrt v$ term in the exponent, and points to Bates (1992) for jump-diffusion applications — the pre-history of the Bates SVJ model in our SV doc §3.5.

---

## 1.5 Practical Relevance to Our Project (fund exposures; `dlab` implementation)

1. **This is the pricing core of Phase 1's `heston.py`.** Implement (H5)–(H6) directly. Implementation caution (post-1993 literature, flagged in our SV doc): the $\ln[(1 - ge^{d\tau})/(1-g)]$ term in C crosses complex branch cuts for long maturities — the **"little Heston trap."** Modern practice (Albrecher et al. 2007) rewrites with $g' = 1/g$ (equivalently flips the sign convention on d) for a continuous integrand; or use the Lewis single-integral / Carr-Madan FFT formulations. Our design already specifies the trap-free CF + Gauss-Legendre.
2. **Calibrate starred parameters, set λ = 0 in code.** (H7) shows options identify only (κ*, θ*, σ, ρ, v₀). Folding λ away is not a simplification but the correct degrees-of-freedom accounting — and the κ*, θ* vs. κ, θ gap is the tradable variance risk premium (SV doc §2's P/Q monitor).
3. **Greeks and exposure work.** $P_1$ *is* the Heston delta ($\partial C/\partial S = P_1$) — the exposure engine gets a smile-consistent delta at the cost of one extra integral, correcting exactly the near-boundary/skewed-book delta errors that flat-vol BS Greeks embed (master doc §11).
4. **The ρ/σ → skew/kurtosis decomposition is a calibration sanity check.** If a fit returns ρ ≈ 0 on an equity index, or moves σ to fix a skew problem, the optimizer is fitting noise — reject and re-seed. This operationalizes SV doc §7's identifiability warnings.
5. **Test-suite anchors from the paper itself:** ATM Heston ≈ ATM BS at matched total variance (a free regression test); ρ = 0 must produce a symmetric smile; long-dated prices must approach BS with variance θ*. Plus our standing rule: Heston MC (full-truncation Euler) must converge to the (H6) price — the test the reference-code Heston failed (master doc bug #9).

---

## 1.5b Additional Implementation Notes (merged 2026-07-13 from the retired duplicate reference)

These items appeared only in the earlier Heston write-up (`quant_finance_paper_reference.md`) and are preserved here so nothing is lost in consolidation:

1. **Calibration parameter-identification expectations.** We fit five parameters (κ\*, θ\*, σ, ρ, v₀) to the implied-vol surface; λ never appears (H7). Expected division of labor when the fit is healthy: **ρ is pinned by the skew, σ by smile curvature, κ\*/θ\* by the term structure, v₀ by short-dated ATM vol.** A fit that resolves these features with the "wrong" parameter (e.g., moving σ to fix skew) is fitting noise — reject and re-seed (this is the operational form of §1.5's sanity check #4). Objective: weighted least squares on implied vols or vega-weighted prices.
2. **Quadrature economics for exposure work.** The inversion integrand is smooth and rapidly decaying — adaptive Gauss-Legendre/Gauss-Lobatto on a truncated domain suffices. For full option chains, **cache f_j(φ) across strikes** (the paper's footnote 3 — only e^(−iφ ln K) changes per strike): pricing a whole chain for exposure calcs costs barely more than pricing one option. Bulk alternatives for later: Carr-Madan FFT, the COS method.
3. **Heston Greeks as a vol-surface risk decomposition.** Beyond Δ and Γ, the model exposes sensitivity coordinates BS hides: **∂/∂v₀ (short-vol risk), ∂/∂θ\* (long-vol risk), ∂/∂ρ (skew risk), ∂/∂σ (smile/convexity risk)**. For a book of equity options, aggregating exposures in these four coordinates is far more informative than a single flat vega number — this is the Heston-native version of the vega/vanna/volga schema the SABR reference (S7) argues for, and a candidate column set for the Phase-3 exposure tables.
4. **ATM invariance, exploited.** Since ATM Heston ≈ ATM BS at matched total variance, **BS vega aggregation is a decent approximation for near-the-money books**; the model's incremental value concentrates in wing/skew exposure — exactly where tail risk lives. A pragmatic triage rule for the exposure engine: flat-vol Greeks for the ATM core, surface-consistent Greeks where |moneyness| is material.
5. **Stochastic-rate guidance from the paper's §2.** For short-dated equity options, adding stochastic rates contributes estimation error for little accuracy gain; **beyond roughly one-year maturities, rate effects start to matter.** American exercise can be bolted on via Barone-Adesi–Whaley (master doc Model 5); jumps via Bates (1992/1996).

---



Short-dated skew too flat (fixed by Bates 1996 jumps; rough Heston 2018 — SV doc §3.5–3.6); calibrated parameters routinely violate Feller $2\kappa\theta \ge \sigma^2$ (fine for CF pricing, demands full-truncation/QE simulation schemes); single variance factor can't fit short- and long-dated smiles at once (double Heston 2009); the λv premium form is an assumption, not a theorem. None of this dents the paper's core legacy: the affine-CF method is the standard toolkit, and (H2) with ρ < 0 remains the default first model for equity index surfaces.

---

## dlab implementation (cross-links, Phase 7 — v0.8.0, 2026-11-30)

Where the paper's results live in `dlab`, with their rows in [`../TRACEABILITY.md`](../TRACEABILITY.md). Conventions (labels, calibration defaults, the Heston parameter names κ, θ, ξ, ρ, v0 for the paper's κ*, θ*, σ, ρ, v₀) are in [`../conventions.md`](../conventions.md) §12; corrections to the specs are the HP entries of `specs/ERRATA.md` (Phase 7 additions HP-30 … HP-33). The single-cell CF pricer `dlab.models.heston.price` predates Phase 7 and is unchanged.

| Paper result | `dlab` | TRACEABILITY |
|---|---|---|
| (H7) starred (risk-neutral) parameters, λ and the P ↔ Q map; Feller as a diagnostic | `dlab.models.heston.HestonParams` (`to_p` / `from_p`, measure `"Q-model:heston"` or `"P"` with an explicit λ), `FellerWarning` | TR-P7-09 |
| (H5)–(H6) over a whole chain, the CF cached across strikes (the paper's footnote 3; §1.5b item 2 above) | `dlab.models.heston.price_grid` (one CF table pass per (T, parameters, node set)) | TR-P7-10 |
| The vol-surface risk coordinates of §1.5b item 3 (∂/∂v₀, ∂/∂θ*, ∂/∂ρ, ∂/∂σ) | `dlab.models.heston.vega_report`, `HestonVegaReport` (four-way vega plus ∂V/∂κ*, each with units) | TR-P7-11 |
| Long-maturity ATM vol (Forde–Jacquier; not √θ*) | `dlab.models.heston.long_maturity_atm_vol` | TR-P7-12 |
| MC convergence to (H6) (§1.5 item 5), full-truncation Euler | `dlab.models.heston.simulate_paths`, `price_mc_vr` (control-variate and conditional estimators) | TR-P7-13 |
| Calibration of (κ*, θ*, σ, ρ, v₀) (§1.5 item 2, §1.5b item 1) | `dlab.calibration.heston.fit_heston` (joint by default; per-slice fits free (ξ, ρ, v0) only, because single-slice five-parameter fits are unidentified, ERRATA HP-30) | TR-P7-14 |

- *Not implemented:* Table 1 and Figures 1–4 (the CF → density inversion and the figure readings HP-05 … HP-08, HP-12) move to Phase 8 (TR-P7-40); calibration to real option chains is data-gated (`../runbooks/phase7_data_gated.md`, TR-P7-37).

---

## 1.7 Glossary Additions

**Characteristic function** — Fourier transform of a distribution; exists always, and for affine models has closed exponential form. **Exponential-affine** — CF of the form $e^{C(\tau) + D(\tau)v + i\phi x}$; the structure that turns PDEs into ODEs. **Share measure / $P_1$** — probability under the numeraire of the asset itself; equals the call's delta. **Price of volatility risk (λ)** — drift adjustment compensating unhedgeable vol exposure; the P↔Q wedge. **Little Heston trap** — branch-cut discontinuity in the original C(τ) formulation; solved by the rotated-g formulation.
