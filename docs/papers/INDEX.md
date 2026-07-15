# docs/papers/ — Foundational Paper Library: Registry & Cross-Paper Index

> **Status:** v1.0 (2026-07-13) — created during the consolidation session that merged four near-duplicate "foundations reference" files into this one-paper-per-file library.
> **Rule going forward:** one paper = one file, named `YYYY-firstauthor-short-title.md`, following the standard template below. New papers register here; per-file "papers queue" sections are retired. Cross-paper synthesis lives here, not in individual files.

---

## 1. Paper Registry

| # | File | Paper | Journal / Source | Status |
|---|---|---|---|---|
| 1 | [`1900-bachelier-theory-of-speculation.md`](1900-bachelier-theory-of-speculation.md) | Bachelier, *Théorie de la Spéculation* (trans. D. May) | Annales ENS, Sér. 3, 17, pp. 21–86 | ✅ Full review (v1; numeric-extraction caveats documented in-file) |
| 2 | [`1952-markowitz-portfolio-selection.md`](1952-markowitz-portfolio-selection.md) | Markowitz, "Portfolio Selection" | J. Finance 7(1), pp. 77–91 | ✅ Full review |
| 3 | [`1973-black-scholes-pricing-of-options.md`](1973-black-scholes-pricing-of-options.md) | Black & Scholes, "The Pricing of Options and Corporate Liabilities" | J. Political Economy 81 | ✅ Full review |
| 4 | [`1973-merton-rational-option-pricing.md`](1973-merton-rational-option-pricing.md) | Merton, "Theory of Rational Option Pricing" | Bell J. Econ. & Mgmt. Sci. 4(1), pp. 141–183 | ✅ Full review (v1, 2026-07-13) |
| 5 | [`1993-heston-closed-form-stochastic-volatility.md`](1993-heston-closed-form-stochastic-volatility.md) | Heston, "A Closed-Form Solution for Options with Stochastic Volatility..." | Rev. Financial Studies 6(2), pp. 327–343 | ✅ Full review (v1.1 — duplicate reference merged in) |
| 6 | [`2002-hagan-sabr-managing-smile-risk.md`](2002-hagan-sabr-managing-smile-risk.md) | Hagan, Kumar, Lesniewski & Woodward, "Managing Smile Risk" (SABR) | Wilmott Magazine, pp. 84–108 | ✅ Full review |
| 7 | [`2014-gjr-volatility-is-rough.md`](2014-gjr-volatility-is-rough.md) | Gatheral, Jaisson & Rosenbaum, "Volatility is Rough" | arXiv:1410.3394 | ✅ Full review |

### Queue (flagged next candidates)

| Paper | Why it's next | Feeds |
|---|---|---|
| **Merton (1974)** — "On the Pricing of Corporate Debt" | Delivers the firm-as-options program conjectured at the close of Merton (1973) and Black-Scholes (1973); structural credit, distance-to-default | Corporate-liability lens; a future credit sleeve of the exposure engine |
| **Cox, Ross & Rubinstein (1979)** — binomial | The lattice that Phase 1's `binomial.py` implements; convergence-to-BS is a core test | Master doc Model 2; Phase 1 tests |
| Bayer-Friz-Gatheral (2016) rough Bergomi · El Euch-Rosenbaum rough Heston (2019) | Successors flagged in the rough-vol review | Rough pricing side |
| Avellaneda & Lee (2010) full paper | Source of record for the eigenportfolio pillar (currently reviewed from research notes) | `../statistical-arbitrage.md` §2 |
| Longstaff-Schwartz (2001) · Barone-Adesi & Whaley (1987) · Bates (1996) · Kou (2002) · Andersen (2008, QE) | Implementation-driving papers for Phases 1–4 | Master doc Models 3/5/6/7 |

---

## 2. The Standard Template

Every paper review follows the same layered treatment (registers ordered from fastest to deepest read; voice-playback consumes the first three cleanly):

1. **TL;DR** — one paragraph, the whole paper.
2. **High-Level Summary** — the argument's structure; why it mattered then and now.
3. **Elementary Explanation** — plain language, analogy-heavy, no unexplained jargon (some files add an ELI5).
4. **Key Equations, Labeled** — every load-bearing equation gets a stable label (E1/H1/S1/B1...) so pillar docs and future code comments can cite them.
5. **Section-by-Section Walkthrough** — mapped to the paper's own structure and page ranges.
6. **Assumptions / Limitations & Later Literature** — what each assumption buys, how it fails, who fixed it.
7. **Practical Relevance to Our Project** — forward-looking implementation notes for `dlab`, the exposure engine, and the fund-workflow (equity + options) context.
8. **Glossary Additions** — terms the paper introduces, in the project's shared vocabulary.

---

## 3. The Successor Map — each model relaxes a named Black-Scholes assumption

The library's organizing principle: BS (1973) states seven "ideal conditions," and the subsequent literature is a map of which condition each successor relaxes.

| BS assumption | Relaxed by | Where reviewed |
|---|---|---|
| Constant, known volatility | Heston (1993) — stochastic mean-reverting variance | Paper 5; master doc Model 6 |
| ...with Brownian (H = 1/2) vol paths | Gatheral-Jaisson-Rosenbaum (2014) — rough vol, H ≈ 0.1 | Paper 7; SV doc §3.6 |
| ...flat across strikes with stable dynamics | SABR (2002) — per-expiry smile with *correct* smile dynamics (and the proof local vol gets them backwards) | Paper 6; SV doc §3.2/§3.7 |
| Continuous sample paths (no gaps) | Merton (1976) jump-diffusion; Kou (2002) | Master doc Model 7 (paper review pending) |
| Constant, known interest rate | Merton (1973) §6 — stochastic rates, maturity-matched bond hedge, integrated total variance | Paper 4, (E7)–(E9) |
| European exercise only | Merton (1973) Part I theorems (no-early-exercise for calls; American puts genuinely harder); CRR (1979); BAW (1987) | Paper 4; master doc Models 2/4/5 |
| No dividends | Merton (1973) §§3, 7 — payout protection, free boundary, smooth pasting | Paper 4, (E10) |
| Lognormal / multiplicative prices | Bachelier (1900) is the *additive* pre-history — normal model, still the quoting standard for rates and spread options | Paper 1 |
| (Pre-history: pricing by expectation, not replication) | Black-Scholes (1973) supplies the no-arbitrage replication argument Bachelier lacked | Papers 1 → 3 |
| (Portfolio context: linear aggregation of exposures) | Markowitz (1952) — valid for the equity sleeve; breaks where options live (gamma/vega) → the scenario-based exposure engine | Paper 2 §5; master doc §11 |

---

## 4. Cross-Paper Concept Index

Grows as papers accumulate. Seeded from the retired duplicate Heston reference (2026-07-13) and extended across the current seven.

| Concept | Introduced / proved in | Notes & downstream |
|---|---|---|
| Martingale / fair-game pricing | Bachelier (1900), central axiom | "The market believes neither in a rise nor a fall"; forward as the fair bet; ancestor of risk-neutral valuation and EMH |
| Prices ↔ heat/diffusion equation | Bachelier (1900) "radiation of probability"; Black-Scholes (1973) Eq. (10) | Kolmogorov equations → BS PDE → every FDM pricer |
| √t scaling of option value & risk | Bachelier (1900), a = k√t | ATM straddle ≈ 0.8·σ√t rules; underlies all horizon scaling of exposures |
| Strike-density identity d²C/dK² = density | Bachelier (1900), 78 years before Breeden-Litzenberger (1978) | Implied-distribution extraction from chains; Merton (1973) Th. 5 gives the first-derivative bound |
| Reflection principle / first-passage / barriers | Bachelier (1900) (André's argument); Merton (1973) §9 closed-form down-and-out | Touch probabilities = 2× terminal; image method → barrier Greeks, stop-loss P&L |
| Covariance as the unit of portfolio risk; efficient frontier | Markowitz (1952), (E6)/(P3) | V = xᵀΣx; the equity-sleeve aggregation engine; critical line → QP optimizers |
| Diversification quality = covariance structure, not count | Markowitz (1952) | Sector/industry exposure aggregation rationale |
| Third moment / skew preference (investing vs. gambling) | Markowitz (1952), (S1) | Anticipates downside risk measures for option-heavy books |
| Delta hedging; replication ⇒ unique price; drift (μ) drops out | Black-Scholes (1973), Eqs. (1), (7) | Preference-free pricing; the seed of Q-measure |
| Option elasticity Ω = SΔ/C; option beta = Ω·βₛ | Black-Scholes (1973), Eq. (15) | Beta-adjusted equity-equivalent exposure for option books |
| Put-call parity (derived) | Black-Scholes (1973) Eq. (25); distribution-free version Merton (1973) Th. 12 | Data-integrity check in the exposure pipeline; fails for American puts (Merton Th. 13) |
| Corporate liabilities as options | Black-Scholes (1973) §"corporate liabilities"; program formalized by Merton (1973) §11 → Merton (1974) | Equity = call on firm assets; default-risk discount; compound options under coupons |
| Dominance principle → model-free bounds | Merton (1973) Part I | Th. 1 true lower bound S − E·P(τ); convexity in strike (no-butterfly); homogeneity; **the invariant test suite** for every pricer |
| No early exercise of calls without dividends | Merton (1973) Th. 2 | Phase-1 scope argument: European pricer + dividend guard covers American calls |
| Free boundary + smooth pasting (proved from optimality) | Merton (1973), (E10); perpetual put closed form (E11) | Spec for American FDM projection; long-maturity convergence tests |
| Stochastic rates via maturity-matched bond; integrated total variance | Merton (1973), (E8)–(E9) | Discount off the traded curve; term-structured σ(t) hook; forward-measure precursor |
| Characteristic-function pricing / Fourier inversion | Heston (1993), (H5)–(H6) | Foundation for Carr-Madan FFT, COS; "hologram" of the distribution |
| Exponential-affine structure → Riccati ODEs | Heston (1993), Appendix | Generalizes to the affine jump-diffusion class (Duffie-Pan-Singleton); Bates CF = Heston × Merton |
| Square-root (CIR) variance process; Feller condition | Heston (1993), (H2) | Simulation schemes: full-truncation Euler, Andersen QE; calibrated params routinely violate Feller |
| ρ owns skew; vol-of-vol owns smile curvature; ATM ≈ model-invariant | Heston (1993) §3 | Calibration sanity checks; BS-vega triage for ATM books |
| Vol risk premium folds into risk-neutral params (κ*, θ*) | Heston (1993), (H7) | λ unidentified from options; κ*,θ* vs κ,θ gap = variance risk premium = the P/Q wedge |
| "Little Heston trap" (branch-cut-safe CF) | Post-1993 literature (Albrecher et al. 2007), flagged in Paper 5 §1.5 | Implement the rotated-g / Lewis form from day one |
| Fit ≠ dynamics; local vol moves the smile the wrong way | SABR (2002) §2.2 | Naive BS delta beats local-vol delta; "a photograph mistaken for a film" |
| Explicit (α, β, ρ, ν) → Black IV map; parameters as quoting language | SABR (2002), (S2)–(S3) | Instant per-expiry calibration; β by convention (β/ρ non-identifiable from one smile) |
| Backbone / beta-skew / vanna-skew / volga decomposition | SABR (2002), (S4) | Each parameter owns one smile feature; vanna & volga as first-class book risks |
| Proportional (not parallel) vega aggregation | SABR (2002), (S7) | Exposure-schema policy: vega, vanna, volga columns per position |
| Two-delta problem (what's held fixed?) / hedging chatter | SABR (2002), (S6) | Sticky-strike vs. sticky-delta; Greek API must name its convention |
| Volatility is rough: H ≈ 0.1 monofractal scaling | GJR (2014), (E1)–(E4) | m(q,Δ) log-log regression = per-asset H, ν estimation pipeline |
| Long memory of vol is (likely) spurious | GJR (2014) §4 | Rough-no-memory model fools standard long-memory tests |
| One-parameter (H) vol forecaster beating HAR/AR | GJR (2014), (E11)–(E12) | P-side forecasting engine candidate; lookback window ∝ horizon |
| Short-dated ATM skew explosion ψ(τ) ~ τ^(H−1/2) | GJR (2014) via Fukasawa, (E2) | Skew extrapolation for short-dated/0DTE-adjacent exposure work; rough Bergomi/rough Heston successors |
| Microstructure origin of roughness (near-critical Hawkes) | GJR (2014) §6, (E14) | Roughness as the macro fingerprint of HFT-era order flow |
| Hedge ratio β as the equity-book delta (estimation ↔ derivation duality) | Cross-pillar synthesis, `../statistical-arbitrage.md` §6 | β drift ↔ gamma/vanna; tail-β ↔ skew; one exposure engine treats both |
| P vs. Q measure; forecast with P, price/hedge with Q, monitor the gap | Synthesis, `../stochastic-volatility-models.md` §2; made precise by Heston (H7) | The seam the whole two-pillar architecture sits on |

---

## 5. Reading Order

- **Historical arc (recommended first pass):** 1 → 2 → 3 → 4 → 5 → 6 → 7 — each paper visibly relaxes an assumption of its predecessors (see §3).
- **Implementation-first:** 3 → 4 → 5 → 6 (the Phase-1/2 pricing stack), then 7 (research layer), with 1 and 2 as context.
- **Exposure-engine-first:** 2 §5 → 3 (Eq. 14–15) → 4 §2.7 → 5 §1.5/§1.5b → 6 §1.5 — the "Practical Relevance" sections in sequence are effectively the Phase-3 requirements document.
