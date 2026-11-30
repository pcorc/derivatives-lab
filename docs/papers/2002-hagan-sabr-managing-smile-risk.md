# Project Reference: Hagan, Kumar, Lesniewski & Woodward (2002), "Managing Smile Risk"

*Wilmott Magazine (2002), pp. 84–108.* | The SABR paper — the smile-quoting standard of rates and FX desks, and the definitive demonstration that local volatility models hedge wrong.

**Status:** v1.0 (2026-07-10) — read in full from the original PDF. Registry and cross-paper concept index: [`INDEX.md`](INDEX.md).
**Consolidation note (2026-07-13):** formerly `sabr_hagan_2002_reference.md`; content unchanged.
**Companions:** `../stochastic-volatility-models.md` §3.2 (family context) and §3.7 (local vol) · `1993-heston-closed-form-stochastic-volatility.md` (the CF-based alternative) · `../option-pricing-models.md` §2.7 (Black-76, the formula SABR feeds).

---

## 1.0 TL;DR

Two results in one paper. **Negative result:** local volatility models (Dupire/Derman-Kani) — then *the* standard for smile management — predict that when the underlying moves, the smile shifts the **opposite** way, contradicting markets; the resulting delta/vega hedges are unstable and can be worse than naive Black-Scholes. **Positive result:** the SABR model ($dF = \alpha F^\beta dW_1$, $d\alpha = \nu\alpha\,dW_2$, correlation ρ), solved by singular perturbation, yields an **explicit algebraic formula mapping (α, β, ρ, ν) → Black implied vol at any strike**. Calibration becomes instant curve-fitting, each parameter controls one visible feature of the smile, the predicted smile dynamics match markets (smile moves *with* the forward), and hedges stabilize. This is why desks quote smiles *in SABR parameters* to this day.

---

## 1.1 High-Level Summary

**The three problems with strike-dependent Black vols (§2.1).** Quoting a different σ per strike means using a different *model* per strike, which breaks: (1) **exotics pricing** — which strike's vol prices a barrier option whose strike and barrier sit at different levels?; (2) **risk consolidation** — if the book is +$1M delta in high strikes and −$1M in low strikes, is it flat? Are vegas added with parallel or proportional vol shifts? You cannot consolidate book risk across strikes without a single self-consistent model; (3) **smile dynamics** — σ(K) presumably also depends on f, so part of measured "vega" is really delta in disguise.

**Why local vol fails (§2.2).** Local vol solves problems (1)–(2) — single model, perfect calibration — but gets (3) exactly backwards. Via earlier singular-perturbation results, the paper shows the local-vol implied smile satisfies $\sigma_B(K, f) \approx \sigma_{loc}(\tfrac12[f + K])$, so calibration forces $\sigma_{loc}(\hat F) = \sigma_B^0(2\hat F - f_0)$ — and then a move of the forward from $f_0$ to $f$ predicts $\sigma_B(K, f) = \sigma_B^0(K + f - f_0)$: **the smile translates opposite to the underlying** (and for a symmetric smile, shifts *upward* whichever way f moves). Since markets move smiles *with* the underlying, the model's vega-correction to delta has the **wrong sign** — Black-Scholes' naive delta, with no correction at all, hedges better than local vol's "self-consistent" one. Deep theoretical aside: any local vol except a pure power law injects an arbitrary "length scale" into F with no financial meaning.

**The SABR model (§2.3).** Keep a single-factor CEV backbone ($F^\beta$, homogeneous — no length scale) and make its volatility α stochastic and lognormal, correlated with F. Deliberately *no mean reversion*: SABR is designed for **one exercise date at a time** (swaptions, caplets — Europeans quoted per expiry), not as a term-structure dynamic model (the "dynamic SABR" of §4/Appendix C handles surfaces via time-dependent parameters and effective-media averaging). Completeness note the authors insist on: stochastic vol does *not* make the market incomplete in practice — vega risk is hedged with other options, exactly as delta is hedged with the underlying.

**The formula and its use (§2–3).** Singular perturbation in small (α, ν) yields the implied-vol formula (S2) below — "formidable" looking but explicit, elementary functions only, and once programmed "we just need to send the options to a Black pricer." Accuracy note from the authors: the final bracketed correction term matters (omitting it can err > 3%); higher-order refinements exist but are superfluous for trading. The qualitative expansion (S4) decomposes the smile into **backbone + beta skew + vanna skew + volga smile**, giving each parameter a job: α = level, ρ = skew, ν = curvature, β = backbone slope/character. Fits to Eurodollar options and USD swaptions are good-to-spectacular; fitted ν falls with expiry while ρ grows more negative — a stylized fact worth remembering.

---

## 1.2 Elementary Explanation

**The core diagnostic is about *dynamics*, not fit.** Two models can both pass perfectly through today's smile and still disagree about tomorrow. Local vol says: if the underlying rallies, today's smile slides *left* (down-strike). Markets say it slides *right*, following the underlying. A hedger cares about tomorrow — the delta of an option includes a term for "how much does my implied vol move when spot moves," and if the model gets the *direction* of that term wrong, the correction actively hurts. That is the whole indictment: local vol is a photograph mistaken for a film.

**What SABR is, in one image.** The forward diffuses with a local-vol-like backbone $F^\beta$ (β = 1 lognormal world, β = 0 normal world), but the volatility knob α is itself a random walk (lognormal, vol-of-vol ν), tied to the forward by correlation ρ. Because the model is *homogeneous* — it doesn't care where zero is, only about ratios — the smile it generates is anchored to the forward and travels with it. Right dynamics, essentially by construction.

**Why traders adopted it: the parameters are dials with labels.** Fit today's smile and: α (or, better, the ATM vol) sets the *height*; ρ tilts the *slope*; ν bends the *curvature*; β sets how ATM vol rides the forward (the backbone) and is not fitted at all — it's chosen by convention or estimated from history, because a single day's smile cannot distinguish β from ρ (both make downward slopes — fitting both is "fitting the noise"). Even better, the paper's recommended reparameterization uses (σ_ATM, β, ρ, ν) with α backed out on the fly: then the fast-moving quantity (ATM vol, updated hourly) is separated from the slow ones (ρ, ν, refit weekly or monthly). That separation of timescales *is* the smile-risk-management discipline of a rates desk.

**Two deltas, one lesson.** Hold α fixed when f moves, or hold σ_ATM fixed? Theory prefers the first; but in markets where vols lag spot moves by days, the second avoids "hedging chatter" — re-marking α up and down as the market catches up, churning the hedge. Model risk lives in these conventions, not just in the SDE.

---

## 1.3 Key Equations (Labeled)

**(S1) The SABR model** (forward measure; F̂(0) = f, α̂(0) = α):

$$d\hat F = \hat\alpha\,\hat F^\beta\,dW_1, \qquad d\hat\alpha = \nu\,\hat\alpha\,dW_2, \qquad dW_1\,dW_2 = \rho\,dt$$

**(S2) The implied Black volatility formula** (the paper's main result; prices then come from Black-76):

$$\sigma_B(K, f) = \frac{\alpha}{(fK)^{(1-\beta)/2}\Big[1 + \frac{(1-\beta)^2}{24}\ln^2\frac fK + \frac{(1-\beta)^4}{1920}\ln^4\frac fK\Big]} \cdot \frac{z}{x(z)} \cdot \Big\{1 + \Big[\frac{(1-\beta)^2}{24}\frac{\alpha^2}{(fK)^{1-\beta}} + \frac{\rho\beta\nu\alpha}{4 (fK)^{(1-\beta)/2}} + \frac{2 - 3\rho^2}{24}\nu^2\Big] T\Big\}$$

$$\text{with}\quad z = \frac\nu\alpha (fK)^{(1-\beta)/2} \ln\frac fK, \qquad x(z) = \ln\left(\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho}\right)$$

**(S3) ATM special case** (K = f; z/x(z) → 1):

$$\sigma_{ATM} = \frac{\alpha}{f^{1-\beta}}\Big\{1 + \Big[\frac{(1-\beta)^2}{24}\frac{\alpha^2}{f^{2-2\beta}} + \frac{\rho\beta\alpha\nu}{4 f^{1-\beta}} + \frac{2-3\rho^2}{24}\nu^2\Big] T\Big\}$$

**(S4) Qualitative decomposition** (near-the-money expansion; not for pricing, for understanding — with $\hat\lambda = \nu f^{1-\beta}/\alpha$ the vol-of-vol strength):

$$\sigma_B(K, f) \approx \underbrace{\frac{\alpha}{f^{1-\beta}}}_{\text{backbone (ATM level)}}\Big\{1 \underbrace{- \tfrac12(1 - \beta)\ln\tfrac Kf}_{\text{beta skew}} \underbrace{+ \tfrac12 \rho\hat\lambda \ln\tfrac Kf}_{\text{vanna skew}} + \underbrace{\tfrac1{12}\big[(1-\beta)^2 + (2 - 3\rho^2)\hat\lambda^2\big]\ln^2\tfrac Kf}_{\text{smile / volga}}\Big\}$$

**(S5) Backbone estimation for β** (log-log regression on historical (f, σ_ATM) pairs): $\;\ln\sigma_{ATM} = \ln\alpha - (1 - \beta)\ln f + \text{small}$

**(S6) SABR delta** (the dynamics fix, vs. local vol's wrong-signed version): $\;\Delta = \dfrac{\partial B}{\partial f} + \dfrac{\partial B}{\partial\sigma_B}\,\dfrac{\partial\sigma_B(K, f;\alpha,\beta,\rho,\nu)}{\partial f}$ — the correction term moves the smile *with* f. Alternative Δ holding σ_ATM (rather than α) fixed adds a term canceling the backbone's vertical motion (zero when β = 1); choose per market to avoid hedging chatter.

**(S7) SABR vega** (risk to α, rescaled to ATM-vol units): $\;\text{vega} \approx \dfrac{\partial B}{\partial\sigma_B}\cdot\dfrac{\sigma_B(K,f)}{\sigma_{ATM}(f)}$ — i.e., **proportional, not parallel, shifts** of the vol curve; plus **vanna** (∂/∂ρ: skew risk) and **volga** (∂/∂ν: smile risk), hedged with away-from-the-money options. All computed by finite-difference bumps of (S2) in practice.

---

## 1.4 Section-by-Section Walkthrough

**§1–2.1 (Setup).** Black's model and implied vol as quoting convention; the three problems of strike-dependent vols (exotics, risk consolidation, smile dynamics) — see §1.1 above. The martingale framework (Appendix A) is a compact reference in its own right: forward measure with the zero-coupon numeraire for calls/puts; **level (annuity) measure** with the PV01 numeraire for swaptions, under which the forward *swap rate* is the martingale — the standard modern treatment, worth internalizing verbatim.

**§2.2 (The local vol indictment).** The two-line singular-perturbation results doing the damage: $\sigma_B(K,f) \approx \sigma_{loc}(\tfrac12[f+K])\{1 + \tfrac1{24}\tfrac{\sigma_{loc}''}{\sigma_{loc}}(f-K)^2 + \dots\}$, hence calibration means $\sigma_{loc}(\hat F) = \sigma_B^0(2\hat F - f_0)$, hence prediction $\sigma_B(K, f) = \sigma_B^0(K + f - f_0)$ — smile moves opposite to f. Worked parabola example: today's smile $\sigma_0 + \gamma(K - f_0)^2$ implies local vol $\sigma_0 + 3\gamma(\hat F - f_0)^2$ (note the *tripled* curvature — a well-known local-vol fingerprint) and a predicted smile that both mistranslates and lifts. Delta decomposes as Black delta + vega × (predicted ∂σ/∂f); the second term has the wrong sign, so **naive Black hedges beat local-vol hedges**.

**§2.3 + Appendix B (SABR and its solution).** Model choice logic: two-factor, homogeneous, simplest reasonable vol process. Appendix B is a masterclass in singular perturbation: forward Kolmogorov → reduce to one dimension via moments → near-identity transforms ("geometric optics") → Gaussian canonical problem → option price → equate to the **normal (Bachelier) model** price to extract an implied *normal* vol (B.59) → convert to Black vol (B.69c = S2). The normal-vol intermediate is itself directly useful (rates desks quote normal vols); special cases β = 0 and β = 1 are pushed to higher order (B.70–B.71).

**§3 (Using it).** Parameter roles and fitting (see §1.2); β from backbone regression (S5) or a priori — β = 1 (FX, "lognormal is natural"), β = 0 (normal; symmetric breakevens; negative-rate-tolerant markets like JPY), β = ½ (US rates desks' CIR heritage). Empirics: Eurodollar options (Mar 1999 Bloomberg) and the m-into-n USD swaption grid (Apr 2000, Cantor): fits good everywhere liquidity exists; fitted **ν decays with expiry** (~76% at 1M to ~25% at 10Y) and **ρ starts near zero and grows negative** (~−1% at 1M to ~−30% at 10Y) — short-dated smiles are curvature-dominated, long-dated ones skew-dominated, matching the general market experience the paper describes. Parameters ρ, ν stable for weeks (because the dynamics are right); σ_ATM re-marked intraday.

**§4 + Appendix C (Dynamic SABR).** For assets with many expiries (FX, equities): time-dependent ρ(t), ν(t), vol path σ(t), analyzed by effective-media theory — constant "effective" parameters $\bar\rho, \bar\nu$ reproduce the time-dependent model per expiry, so calibrating a *surface* is no harder than calibrating each smile. (The body text of §4 is visibly unfinished in this working-paper version — bullet notes rather than prose — a charming artifact of one of the most-cited practitioner papers ever.)

---

## 1.5 Practical Relevance to Our Project (fund exposures; `dlab` implementation)

1. **§2.1 is our exposure engine's problem statement, written by practitioners in 2002.** "Consolidating the delta and vega risks of all options on a given asset before hedging, so that only the net exposure of the book is hedged" — that is Phase 3, verbatim. The paper's answer — one self-consistent smile model per underlying, then sum risks — is the architectural argument for computing book Greeks *through* a fitted smile (SABR or Heston) rather than through per-strike flat-vol BS.
2. **Vega aggregation policy.** (S7) settles a question the master doc §11 raised: bump vols *proportionally* (each strike by an amount ∝ its own σ_B), not in parallel, when consolidating vega — and vanna/volga become first-class book risks with their own hedges (wing options). The exposure schema should carry vega, vanna, volga columns per position.
3. **Implementation (Phase 2, `vol/` module):** (S2)–(S3) as a vectorized `sabr_implied_vol(K, f, T, alpha, beta, rho, nu)`; α↔σ_ATM inversion via (S3) (cubic in α — solve on the fly as the paper suggests); calibration = least squares on (ρ, ν) with (β, σ_ATM) given. Guard rails from the later literature (SV doc §7): Hagan's expansion can imply negative density at very low strikes / long expiries — add a wing-arbitrage check; use shifted SABR $(F + s)^\beta$ for near-zero/negative underlyings.
4. **The two-delta discussion (S6) generalizes.** "Which quantities do you hold fixed when computing delta" is a live policy question for *any* smile model — sticky-strike vs. sticky-delta debates are this section wearing different clothes. Our Greek API should name its convention explicitly (the master doc's raw-Greeks-plus-display-scaling rule, extended to smile conventions).
5. **A ready-made test pair with Heston:** both models fitted to the same synthetic smile must produce (a) similar vanilla prices, (b) *different* forward-smile dynamics — a beautiful demonstration test of "fit is not dynamics," the paper's central theme and our SV doc's meta-rule (3).

---

## 1.6 Limitations & Later Literature

Per-expiry model, not a term-structure model (dynamic SABR / effective media only partially resolves this; no mean reversion by design). The Hagan expansion is asymptotic — degrades at long expiry, high ν, and low strikes, where it can imply arbitrage (negative densities); fixes include Obłój's refinement, arbitrage-free SABR via the density PDE (Hagan et al. 2014), and exact/numerical SABR. Negative rates broke $F^\beta$ → shifted and free-boundary SABR. β/ρ non-identifiability from one smile is by design, not defect — but it means SABR parameters are conventions as much as estimates, and comparing ρ across desks requires knowing their β. None of this has dislodged SABR as the quoting language of rates/FX smiles.

---

## dlab implementation (cross-links, Phase 7 — v0.8.0, 2026-11-30)

Where the paper's results live in `dlab`, with their rows in [`../TRACEABILITY.md`](../TRACEABILITY.md). Conventions (forward-based signature, label `"Q-model:sabr"`, delta conventions and fit modes) are in [`../conventions.md`](../conventions.md) §12; corrections to the specs are the MS entries of `specs/ERRATA.md` (MS-09 and the Phase 7 additions MS-33 … MS-38). §1.5 item 3 above planned a `sabr_implied_vol(K, f, T, …)`; it shipped as `dlab.vol.sabr.hagan_vol(K, F, T, alpha, beta, rho, nu)`.

| Paper result | `dlab` | TRACEABILITY |
|---|---|---|
| (S2)–(S3) Hagan implied vol, the ATM vol and the α ↔ σ_ATM cubic | `dlab.vol.sabr.hagan_vol`, `hagan_atm_vol`, `alpha_from_atm` (smallest positive root on the increasing branch; ERRATA MS-35 and its review-round clarification) | TR-P7-17 |
| (S6) deltas and (S7) vega / vanna / volga risks | `dlab.vol.sabr.price` (Black-76 at σ_B; deltas α-fixed by default, σ_ATM-fixed, sticky-strike and Bartlett [X]), `sabr_risks` (rho_risk, nu_risk) | TR-P7-18 |
| The wing-arbitrage guard rail (§1.5 item 3) and the backbone β | `dlab.vol.sabr.density_check` (`SABRDensityWarning`), `backbone_beta` | TR-P7-19 |
| Calibration of (ρ, ν) with β fixed and σ_ATM given (§1.5 item 3) | `dlab.calibration.sabr.fit_smile` (`"atm"` and `"free"` modes; `dlab.vol.sabr.fit_smile` is the documented entry point) | TR-P7-20 |

- *Not implemented:* shifted and normal SABR for near-zero or negative underlyings (deferred, catalog MS.C27); the market-data smile figures are data-gated (`../runbooks/phase7_data_gated.md`, TR-P7-37).

---

## 1.7 Glossary Additions

**Backbone** — the curve σ_ATM(f) traced as the forward moves; slope set by β. **Beta skew / vanna skew** — skew from the CEV backbone vs. skew from spot-vol correlation; observationally near-equivalent in one snapshot. **Volga (vol-gamma)** — second-order vol risk; the smile-curvature exposure, driven by ν; the paper's "adverse selection" intuition: far-from-the-money strikes are reached, on average, in high-vol states. **Vanna** — ∂²V/∂f∂σ; skew risk. **Level / annuity / PV01 measure** — the swaption numeraire under which the forward swap rate is a martingale. **Hedging chatter** — hedge churn caused by re-marking model parameters that lag the market; motivates the σ_ATM-fixed delta. **Effective media** — replacing time-dependent parameters with constants that reproduce the same option prices per expiry.
